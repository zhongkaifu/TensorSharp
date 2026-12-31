// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// metal-step-bench: a dense product of a decoder step on TensorSharp's Metal kernels, by the number of simdgroups that share the inputs of a
// threadgroup's columns, without a model. TensorSharp.GGML.Native/tsg_metal_step.mm picks that number (dense_simdgroups,
// rows_simdgroups) by what this prints: time it on a new GPU before changing either.
//
//   metal-step-bench FORMAT INPUTS COLUMNS ROWS[,ROWS...]
//
// Formats: q8_0, q4_K, q5_K, q6_K, f16, bf16, f32. Up to 16 rows of q8_0 take the few-row kernels (tsg_step_dense.metal), everything else the tiles of 32
// rows, or of 16 for a K-quant's step of no more (tsg_step_rows.metal). A launch multiplies the same rows by one matrix after another, each behind a barrier, for about 30 ms: the
// weights come from memory as in a model's step, and the GPU reaches the clock it has there. Printed are the GPU's time a product,
// the median of seven launches, and how far the results are from sums in F64, as a share of their size. Run it alone on the machine.
//
// Build, from the repository root:
//   clang++ -std=c++17 -O2 -fobjc-arc eng/metal-step-bench/metal-step-bench.mm -framework Metal -framework Foundation -o artifacts/metal-step-bench
// Run it there too: the kernels are read from TensorSharp.GGML.Native/tsm/kernels.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace
{
    struct FewArgs { std::uint32_t K, N, T, row_bytes, ld_x, ld_y; };   // TsgDenseArgs
    struct RowsArgs { std::uint32_t K, N, T, row_bytes, ld_y; float limit, unit; };   // TsgRowsArgs

    struct Format { const char *name, *kernel; int values, bytes; };    // of a block
    constexpr Format kFormats[] = { { "q8_0", "q8", 32, 34 }, { "q4_K", "q4k", 256, 144 }, { "q5_K", "q5k", 256, 176 }, { "q6_K", "q6", 256, 210 },
                                    { "f16", "f16", 1, 2 }, { "bf16", "bf16", 1, 2 }, { "f32", "f32", 1, 4 } };

    float bf16(std::uint16_t v) { const std::uint32_t bits = std::uint32_t(v) << 16; float f; std::memcpy(&f, &bits, 4); return f; }
    template <typename T> T read(const std::uint8_t* p) { T v; std::memcpy(&v, p, sizeof v); return v; }

    // Valid blocks of random values.
    void fill(const Format& f, std::uint8_t* w, std::size_t bytes)
    {
        std::mt19937_64 rng(5);
        const std::string name = f.name;
        if (f.values > 1)
        {
            for (std::size_t i = 0; i + 8 <= bytes; i += 8) { const std::uint64_t v = rng(); std::memcpy(w + i, &v, 8); }
            for (std::size_t b = 0; b + f.bytes <= bytes; b += f.bytes)
            {
                const __fp16 d = name == "q8_0" ? 7e-4f + 3e-6f * float(b / f.bytes % 101) : 1e-5f + 1e-7f * float(b / f.bytes % 101);
                std::memcpy(w + b + (name == "q6_K" ? 208 : 0), &d, 2);
                if (name == "q4_K" || name == "q5_K") { const __fp16 least = 1.3e-5f; std::memcpy(w + b + 2, &least, 2); }
            }
            return;
        }
        std::normal_distribution<float> normal(0, 0.02f);
        std::vector<float> values(1 << 20);
        for (float& v : values) v = normal(rng);
        for (std::size_t i = 0; (i + 1) * f.bytes <= bytes; i++)
        {
            const float v = values[(i * 7 + i / values.size()) % values.size()];
            if (name == "f32") std::memcpy(w + i * 4, &v, 4);
            else if (name == "f16") { const __fp16 h = v; std::memcpy(w + i * 2, &h, 2); }
            else { std::uint32_t bits; std::memcpy(&bits, &v, 4); const std::uint16_t h = std::uint16_t(bits >> 16); std::memcpy(w + i * 2, &h, 2); }
        }
    }

    // Input k of a weight row, as ggml dequantizes it.
    double value(const Format& f, const std::uint8_t* row, int k)
    {
        const std::string name = f.name;
        if (name == "f32") return read<float>(row + k * 4);
        if (name == "f16") return double(read<__fp16>(row + k * 2));
        if (name == "bf16") return bf16(read<std::uint16_t>(row + k * 2));
        const std::uint8_t* b = row + k / f.values * f.bytes;
        if (name == "q8_0") return double(read<__fp16>(b)) * double(std::int8_t(b[2 + k % 32]));
        const int e = k % 256, half = e / 128, part = e / 32 % 4, l = e % 32;
        if (name != "q6_K")
        {
            const int g = e / 32, codes = name == "q5_K" ? 48 : 16;
            const std::uint8_t *s = b + 4, *m = b + 8, *high = b + 12;
            const int scale = g < 4 ? s[g] & 63 : (high[g - 4] & 15) | (s[g - 4] >> 6) << 4, least = g < 4 ? m[g] & 63 : (high[g - 4] >> 4) | (m[g - 4] >> 6) << 4;
            int code = b[codes + 32 * (g / 2) + l] >> (4 * (g % 2)) & 15;
            if (name == "q5_K") code |= (b[16 + l] >> g & 1) << 4;
            return double(read<__fp16>(b)) * scale * code - double(read<__fp16>(b + 2)) * least;
        }
        const int low = b[64 * half + 32 * (part & 1) + l], high = b[128 + 32 * half + l];
        const int code = ((part & 2) != 0 ? low >> 4 : low & 15) | (high >> (2 * part) & 3) << 4;
        return double(read<__fp16>(b + 208)) * double(std::int8_t(b[192 + e / 16])) * (code - 32);
    }

    [[noreturn]] void fail(const std::string& what) { std::fprintf(stderr, "%s\n", what.c_str()); std::exit(1); }
    std::string text(NSError* e) { return e ? e.localizedDescription.UTF8String : "?"; }
}

int main(int argc, char** argv)
{
    @autoreleasepool
    {
        const Format* format = nullptr;
        for (const Format& f : kFormats) if (argc == 5 && std::strcmp(argv[1], f.name) == 0) format = &f;
        if (format == nullptr) fail("metal-step-bench q8_0|q4_K|q5_K|q6_K|f16|bf16|f32 INPUTS COLUMNS ROWS[,ROWS...]");
        const std::uint32_t K = std::uint32_t(std::atoi(argv[2])), N = std::uint32_t(std::atoi(argv[3]));
        const bool blocks = format->values == 256, q8 = std::strcmp(format->name, "q8_0") == 0;
        if (K == 0 || N == 0 || K % (blocks ? 256 : 32) != 0) fail("a matrix of whole blocks, 32 inputs at least");
        std::vector<std::uint32_t> rows;
        std::stringstream list(argv[4]);
        for (std::string part; std::getline(list, part, ',');) rows.push_back(std::uint32_t(std::max(1, std::atoi(part.c_str()))));

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        NSError* error = nil;
        NSMutableString* source = [NSMutableString stringWithString:@"#include <metal_stdlib>\n#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                                                                     "using namespace metal;\nusing namespace mpp::tensor_ops;\n"];
        for (NSString* name in @[ @"tile", @"dense", @"experts", @"hc", @"rows" ])   // the order of kTsgStepSource (CMakeLists.txt)
        {
            NSString* path = [NSString stringWithFormat:@"TensorSharp.GGML.Native/tsm/kernels/tsg_step_%@.metal", name];
            NSString* kernels = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&error];
            if (kernels == nil) fail(text(error) + " (run it from the repository root)");
            [source appendString:kernels];
            [source appendString:@"\n"];
        }
        MTLCompileOptions* options = [MTLCompileOptions new];
        options.languageVersion = (MTLLanguageVersion) (4 << 16);
        id<MTLLibrary> library = [device newLibraryWithSource:source options:options error:&error];
        if (library == nil) fail(text(error));
        const auto pipeline = [&](const std::string& name, int simdgroups, bool low) {
            MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
            const std::uint16_t sums = std::uint16_t(simdgroups), then = 0;
            const bool ragged = N % (name.find("tsg_step") == 0 ? 16 : 32) != 0, no = false;
            [constants setConstantValue:&sums type:MTLDataTypeUShort atIndex:0];
            [constants setConstantValue:&ragged type:MTLDataTypeBool atIndex:1];
            [constants setConstantValue:&no type:MTLDataTypeBool atIndex:2];
            [constants setConstantValue:&then type:MTLDataTypeUShort atIndex:3];
            [constants setConstantValue:&no type:MTLDataTypeBool atIndex:4];
            [constants setConstantValue:&low type:MTLDataTypeBool atIndex:5];
            id<MTLFunction> f = [library newFunctionWithName:[NSString stringWithUTF8String:name.c_str()] constantValues:constants error:&error];
            id<MTLComputePipelineState> p = f == nil ? nil : [device newComputePipelineStateWithFunction:f error:&error];
            if (p == nil) fail(name + ": " + text(error));
            return p;
        };

        const std::size_t row_bytes = std::size_t(K) / format->values * format->bytes, matrix = row_bytes * N;
        const std::size_t stride = (matrix + 15) / 16 * 16, copies = std::max<std::size_t>(1, std::min<std::size_t>(400, (std::size_t(1200) << 20) / stride));
        id<MTLBuffer> weights = [device newBufferWithLength:stride * copies options:MTLResourceStorageModeShared];
        std::uint8_t* first = static_cast<std::uint8_t*>(weights.contents);
        fill(*format, first, matrix);
        for (std::size_t c = 1; c < copies; c++) std::memcpy(first + c * stride, first, matrix);
        std::printf("%s [%u, %u], %.2f MB\n", format->name, K, N, double(matrix) / 1e6);

        for (const std::uint32_t T : rows)
        {
            const bool few = q8 && T <= 16;
            const std::uint32_t whole = (T + 31) / 32 * 32;
            std::mt19937_64 rng(7);
            std::normal_distribution<float> normal(0, 1.7f);
            std::vector<double> x(std::size_t(K) * T);
            id<MTLBuffer> input = [device newBufferWithLength:few ? x.size() * 4 : std::size_t(K) * whole * 2 + whole * 4 options:MTLResourceStorageModeShared];
            for (std::size_t i = 0; i < x.size(); i++)
            {
                const float v = normal(rng);
                const __fp16 h = v;
                if (few) { static_cast<float*>(input.contents)[i] = v; x[i] = v; }
                else { static_cast<__fp16*>(input.contents)[i] = h; x[i] = double(h); }
            }
            float* scales = few ? nullptr : reinterpret_cast<float*>(static_cast<__fp16*>(input.contents) + std::size_t(K) * whole);
            if (!few) std::fill(scales, scales + whole, 1.0f);
            id<MTLBuffer> result = [device newBufferWithLength:std::size_t(N) * T * 4 options:MTLResourceStorageModeShared];
            std::printf("%5u rows:", T);
            for (int s = 1; s <= 32; s *= 2)
            {
                const std::size_t part = few ? std::size_t(s) * (T <= 8 ? 1 : 2) * 512 : std::size_t(s) * (blocks ? 6144 : 4096);
                if (s > int(K / (blocks ? 256 : 32)) || part > 32768) continue;
                id<MTLComputePipelineState> p = pipeline(few ? (T <= 8 ? "tsg_step_dense_q8_8" : "tsg_step_dense_q8_16") : std::string("tsg_rows_dense_") + format->kernel, s, blocks && T <= 16);
                if (p.maxTotalThreadsPerThreadgroup < NSUInteger(32 * s)) continue;
                const auto launch = [&](std::size_t products) {   // GPU seconds
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    [enc setComputePipelineState:p];
                    [enc setBuffer:input offset:0 atIndex:1];
                    [enc setBuffer:result offset:0 atIndex:3];
                    [enc setThreadgroupMemoryLength:few ? part : std::size_t(s) * 4096 atIndex:0];
                    if (few) { const FewArgs a{ K, N, T, std::uint32_t(row_bytes), K, N }; [enc setBytes:&a length:sizeof a atIndex:0]; }
                    else
                    {
                        const RowsArgs a{ K, N, T, std::uint32_t(row_bytes), N, 0.0f, 1.0f };
                        [enc setBytes:&a length:sizeof a atIndex:0];
                        [enc setBuffer:input offset:std::size_t(K) * whole * 2 atIndex:4];
                        for (int unused : { 5, 6, 7 }) [enc setBuffer:input offset:0 atIndex:NSUInteger(unused)];
                        if (blocks) [enc setThreadgroupMemoryLength:std::size_t(s) * 2048 atIndex:1];
                    }
                    for (std::size_t i = 0; i < products; i++)
                    {
                        [enc setBuffer:weights offset:i % copies * stride atIndex:2];
                        [enc dispatchThreadgroups:few ? MTLSizeMake((N + 15) / 16, 1, 1) : MTLSizeMake(whole / 32, (N + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(NSUInteger(32 * s), 1, 1)];
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.error != nil) fail(text(cb.error));
                    return cb.GPUEndTime - cb.GPUStartTime;
                };
                launch(1);
                double off = 0, all = 0;
                const float* y = static_cast<const float*>(result.contents);
                for (std::uint32_t n = 0; n < N; n += N > 200 ? 61 : 3)
                    for (std::uint32_t t = 0; t < T; t += T > 1 ? std::max(1u, (T - 1) / 3) : 1)
                    {
                        double sum = 0;
                        for (std::uint32_t k = 0; k < K; k++) sum += value(*format, first + n * row_bytes, int(k)) * x[std::size_t(t) * K + k];
                        off += std::pow(y[std::size_t(t) * N + n] - sum, 2);
                        all += sum * sum;
                    }
                const std::size_t products = std::max<std::size_t>(8, std::size_t(0.03 / std::max(1e-6, launch(16) / 16)));
                std::vector<double> times;
                for (int i = 0; i < 7; i++) times.push_back(launch(products) / double(products));
                std::sort(times.begin(), times.end());
                std::printf("  %d: %.1f us (%.1e)", s, times[3] * 1e6, std::sqrt(off / all));
                std::fflush(stdout);
            }
            std::printf("\n");
        }
    }
    return 0;
}
