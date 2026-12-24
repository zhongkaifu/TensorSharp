// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_metal_stream.h. Uses ggml-metal's unchanged device and op-encoder helpers at the build revision.
#include "tsg_metal_stream.h"
#include "ggml_ops_internal.h"
#include "ggml-backend-impl.h"
#include "ggml-metal.h"
#include "ggml-metal/ggml-metal-device.h"
#include "ggml-metal/ggml-metal-fusion.h"
#include "ggml-metal/ggml-metal-ops.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <time.h>
#include <vector>

namespace
{
    // The nodes a command buffer holds: the first ones few, so that the device starts early, then as many as ggml-metal's.
    constexpr int kFirstNodes = 48;
    constexpr int kNodes = 256;

    // The clock of a command buffer's GPUStartTime and GPUEndTime, and the calling thread's CPU time, in seconds.
    double uptime() { return static_cast<double>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) * 1e-9; }
    double thread_cpu() { return static_cast<double>(clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)) * 1e-9; }

    struct Sent
    {
        id<MTLCommandBuffer> buffer;
        double committed;    // when the host submitted it (diagnostic)
        std::string label;   // what it holds (diagnostic level 2)
    };

    // TS_METAL_STREAM_STATS: running sums over the graphs of one shape (seconds).
    struct Shape
    {
        long seen = 0, n = 0;
        double wall = 0, wall_min = 1e30, host = 0, ggml = 0, wait = 0, cpu = 0, busy = 0, span = 0, gaps = 0, starved = 0,
               first_commit = 0, first_start = 0, tail = 0, scheduling = 0, buffers = 0, stretches = 0, own = 0;
        std::map<std::string, std::array<double, 3>> labels;   // command buffers, device seconds, idle seconds before
    };

    struct Stream
    {
        std::mutex mu;
        ggml_metal_device_t device = nullptr;   // the open stream's (null: closed)
        id<MTLCommandBuffer> open = nil;
        std::vector<Sent> sent;                 // the graph's submitted command buffers, in order
        int encoded = 0, budget = kFirstNodes;
        bool failed = false;                    // a command buffer of an earlier, unanswered graph failed
        bool pending = false;                   // ended without a wait: the last buffers may still run
        long graphs = 0;                        // the streams opened so far
        // The diagnostic's view of the open graph.
        std::string key, label;
        double began = 0, cpu_began = 0, encoded_at = 0, in_ggml = 0;
        int stretches = 0, own = 0;
        std::map<std::string, Shape> shapes;
    };
    Stream& stream() { static Stream s; return s; }

    int stats_level()
    {
        static const int level = [] {
            const char* v = std::getenv("TS_METAL_STREAM_STATS");
            return v != nullptr && v[0] >= '1' && v[0] <= '2' ? v[0] - '0' : 0;
        }();
        return level;
    }

    bool is_view(const ggml_tensor* t)
    {
        return t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE
            || t->op == GGML_OP_TRANSPOSE;
    }

    // Under s.mu.
    id<MTLCommandBuffer> buffer(Stream& s)
    {
        if (s.open == nil)
        {
            s.open = [(__bridge id<MTLCommandQueue>) ggml_metal_device_get_queue(s.device) commandBufferWithUnretainedReferences];
            [s.open enqueue];
        }
        return s.open;
    }

    // Under s.mu.
    void submit(Stream& s)
    {
        if (s.open == nil) return;
        [s.open commit];
        s.sent.push_back({ s.open, stats_level() != 0 ? uptime() : 0.0, std::move(s.label) });
        s.label.clear();
        s.open = nil;
        s.encoded = 0;
        s.budget = kNodes;
    }

    // Under s.mu.
    void count(Stream& s, int nodes)
    {
        s.encoded += nodes;
        if (s.encoded >= s.budget || stats_level() == 2) submit(s);
    }

    // Under s.mu, the graph's command buffers complete: the diagnostic's sums and its lines.
    void note(Stream& s, double done)
    {
        if (s.sent.empty() || s.key.empty()) return;
        Shape& a = s.shapes[s.key];
        if (++a.seen <= 2) return;   // a shape's first graphs compile pipelines
        const double wall = done - s.began;
        double busy = 0, gaps = 0, starved = 0, scheduling = 0, end = 0;
        for (std::size_t i = 0; i < s.sent.size(); i++)
        {
            id<MTLCommandBuffer> b = s.sent[i].buffer;
            const double from = b.GPUStartTime, to = b.GPUEndTime, gap = i > 0 ? std::max(0.0, from - end) : 0.0;
            busy += to - from;
            gaps += gap;
            if (i > 0) starved += std::max(0.0, s.sent[i].committed - end);
            scheduling += b.kernelEndTime - b.kernelStartTime;
            if (stats_level() == 2)
            {
                auto& l = a.labels[s.sent[i].label];
                l[0] += 1;
                l[1] += to - from;
                l[2] += gap;
            }
            end = to;
        }
        const double start = s.sent.front().buffer.GPUStartTime;
        a.n++;
        a.wall += wall;
        a.wall_min = std::min(a.wall_min, wall);
        a.host += s.encoded_at - s.began;
        a.ggml += s.in_ggml;
        a.wait += done - s.encoded_at;
        a.cpu += thread_cpu() - s.cpu_began;
        a.busy += busy;
        a.span += end - start;
        a.gaps += gaps;
        a.starved += starved;
        a.first_commit += s.sent.front().committed - s.began;
        a.first_start += start - s.began;
        a.tail += done - end;
        a.scheduling += scheduling;
        a.buffers += static_cast<double>(s.sent.size());
        a.stretches += s.stretches;
        a.own += s.own;
        if (a.n % 16 != 0) return;
        const double ms = 1e3 / static_cast<double>(a.n), per = 1.0 / static_cast<double>(a.n);
        std::fprintf(stderr, "[metal stream] %s: n=%ld wall %.2f (min %.2f) ms | host %.2f (ggml %.2f in %.0f stretches, the rest for %.0f "
                             "kernels) wait %.2f cpu %.2f | %.0f buffers: device busy %.2f span %.2f idle %.2f (waiting for the host %.2f) "
                             "first commit %.2f first start %.2f tail %.2f scheduling %.2f\n",
                     s.key.c_str(), a.n, a.wall * ms, a.wall_min * 1e3, a.host * ms, a.ggml * ms, a.stretches * per, a.own * per,
                     a.wait * ms, a.cpu * ms, a.buffers * per, a.busy * ms, a.span * ms, a.gaps * ms, a.starved * ms, a.first_commit * ms,
                     a.first_start * ms, a.tail * ms, a.scheduling * ms);
        if (stats_level() != 2) return;
        std::vector<std::pair<double, std::string>> order;
        for (const auto& [name, l] : a.labels) order.emplace_back(-l[1], name);
        std::sort(order.begin(), order.end());
        for (std::size_t i = 0; i < order.size() && i < 24; i++)
        {
            const auto& l = a.labels[order[i].second];
            std::fprintf(stderr, "[metal stream]   %s | %s: %.1f a graph, %.1f us each on the device (%.2f ms a graph), %.1f us idle before\n",
                         s.key.c_str(), order[i].second.c_str(), l[0] * per, l[1] / l[0] * 1e6, l[1] * ms, l[2] / l[0] * 1e6);
        }
    }

    // Under s.mu: waits for the graph's command buffers and answers whether the device ran them all.
    bool settle(Stream& s)
    {
        bool ok = !s.failed;
        if (!s.sent.empty()) [s.sent.back().buffer waitUntilCompleted];
        const double done = stats_level() != 0 ? uptime() : 0.0;
        // A queue runs its command buffers in order: the earlier ones ended before the last.
        for (const Sent& sent : s.sent)
            if (sent.buffer.status == MTLCommandBufferStatusError)
            {
                std::fprintf(stderr, "[metal stream] a command buffer failed: %s\n",
                             sent.buffer.error ? sent.buffer.error.localizedDescription.UTF8String : "?");
                ok = false;
            }
        if (stats_level() != 0) note(s, done);
        s.sent.clear();
        s.pending = false;
        s.failed = false;
        return ok;
    }
}

namespace tsg
{
int metal_stream_stats() { return stats_level(); }

bool metal_stream_begin(ggml_backend* backend, const ggml_cgraph* graph, const char* tag)
{
    // TS_METAL_STREAM=0 submits every stretch and kernel by itself (measurements).
    static const bool off = [] { const char* v = std::getenv("TS_METAL_STREAM"); return v != nullptr && v[0] == '0'; }();
    if (off || backend == nullptr || !ggml_backend_is_metal(backend)) return false;
    Stream& s = stream();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.device != nullptr) return false;
    // A graph that ended without a wait and was never asked about: its failure is this graph's.
    if (s.pending)
    {
        @autoreleasepool { s.failed = !settle(s); }
    }
    s.device = static_cast<ggml_metal_device_t>(ggml_backend_get_device(backend)->context);
    s.graphs++;
    s.encoded = 0;
    s.budget = kFirstNodes;
    s.label.clear();
    s.key.clear();
    if (stats_level() != 0 && graph != nullptr)
    {
        // A shape = the graph's nodes and the bytes they write: a verify window of other rows is another shape.
        const int n = ggml_graph_n_nodes(const_cast<ggml_cgraph*>(graph));
        std::size_t bytes = 0;
        for (int i = 0; i < n; i++)
        {
            const ggml_tensor* t = ggml_graph_node(const_cast<ggml_cgraph*>(graph), i);
            if (!is_view(t)) bytes += ggml_nbytes(t);
        }
        s.key = std::string(tag != nullptr ? tag : "graph") + " nodes=" + std::to_string(n) + " kb=" + std::to_string(bytes >> 10);
        s.in_ggml = 0;
        s.stretches = s.own = 0;
        s.began = uptime();
        s.cpu_began = thread_cpu();
    }
    ggml_metal_device_rsets_keep_alive(s.device);   // the buffers stay wired, as for ggml-metal's own graphs
    return true;
}

bool metal_stream_active()
{
    Stream& s = stream();
    std::lock_guard<std::mutex> lock(s.mu);
    return s.device != nullptr;
}

long metal_stream_graph()
{
    Stream& s = stream();
    std::lock_guard<std::mutex> lock(s.mu);
    return s.device != nullptr ? s.graphs : 0;
}

void* metal_stream_buffer()
{
    Stream& s = stream();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.device == nullptr) return nullptr;
    @autoreleasepool { return (__bridge void*) buffer(s); }
}

void metal_stream_label(const char* what)
{
    if (stats_level() != 2) return;
    Stream& s = stream();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.label.empty() && what != nullptr) s.label = what;
}

bool metal_stream_ggml(ggml_cgraph* graph, int from, int to)
{
    Stream& s = stream();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.device == nullptr)
    {
        set_last_error("metal stream: no open stream");
        return false;
    }
    const double began = stats_level() != 0 ? uptime() : 0.0;
    bool ok = true;
    @autoreleasepool
    {
        for (int i0 = from; ok && i0 < to;)
        {
            // What the open command buffer still takes; it ends at the end of a group ggml-metal may fuse, as the
            // command buffers of ggml-metal's own graph compute do (a fusion cannot span two).
            const int room = std::max(1, s.budget - s.encoded);
            int i1 = to;
            if (to - i0 > room)
            {
                i1 = i0;
                while (i1 < i0 + room) i1 += ggml_metal_fusion_max(graph, i1);
                i1 = std::min(i1, to);
            }
            ggml_metal_op_t ops = ggml_metal_op_init(s.device, (__bridge ggml_metal_cmd_buf_t) buffer(s), graph,
                                                     ggml_metal_device_get_fusion_info(s.device), i0, i1,
                                                     /*use_concurrency =*/ true, /*use_capture =*/ false, /*debug_graph =*/ 0);
            const int n = ggml_metal_op_n_nodes(ops);
            for (int i = 0; i < n;)
            {
                const int taken = ggml_metal_op_encode(ops, i);
                if (taken <= 0)
                {
                    ok = false;
                    break;
                }
                i += taken;
            }
            ggml_metal_op_free(ops);
            if (stats_level() == 2 && s.label.empty())
            {
                // One node by itself is named; anything longer is "ggml".
                const ggml_tensor* only = nullptr;
                int work = 0;
                for (int i = i0; i < i1; i++)
                {
                    const ggml_tensor* t = ggml_graph_node(graph, i);
                    if (is_view(t) || ggml_is_empty(t)) continue;
                    work++;
                    only = t;
                }
                if (work == 1)
                {
                    const ggml_tensor* w = only->src[0];
                    char text[160];
                    std::snprintf(text, sizeof(text), "ggml %s %s [%lld, %lld] -> [%lld, %lld, %lld]", ggml_op_name(only->op),
                                  w != nullptr ? ggml_type_name(w->type) : "-", w != nullptr ? static_cast<long long>(w->ne[0]) : 0LL,
                                  w != nullptr ? static_cast<long long>(w->ne[1]) : 0LL, static_cast<long long>(only->ne[0]),
                                  static_cast<long long>(only->ne[1]), static_cast<long long>(only->ne[2]));
                    s.label = text;
                }
                else
                    s.label = work == 0 ? "ggml (views)" : work <= 4 ? "ggml 2-4 nodes" : work <= 16 ? "ggml 5-16 nodes" : "ggml 17+ nodes";
            }
            count(s, i1 - i0);
            i0 = i1;
        }
    }
    if (stats_level() != 0)
    {
        s.in_ggml += uptime() - began;
        s.stretches++;
    }
    if (!ok) set_last_error("metal stream: ggml-metal could not encode a node");
    return ok;
}

void metal_stream_encoded(int nodes)
{
    Stream& s = stream();
    std::lock_guard<std::mutex> lock(s.mu);
    if (stats_level() != 0) s.own += nodes;
    @autoreleasepool { count(s, nodes); }
}

void metal_stream_submit(bool wait)
{
    Stream& s = stream();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool
    {
        submit(s);
        if (wait && !s.sent.empty()) [s.sent.back().buffer waitUntilCompleted];
    }
}

bool metal_stream_end(bool wait)
{
    Stream& s = stream();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool
    {
        submit(s);
        s.device = nullptr;
        if (stats_level() != 0) s.encoded_at = uptime();
        if (!wait)
        {
            s.pending = true;
            return true;
        }
        return settle(s);
    }
}

bool metal_stream_wait()
{
    Stream& s = stream();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.pending) return true;
    @autoreleasepool { return settle(s); }
}
} // namespace tsg
