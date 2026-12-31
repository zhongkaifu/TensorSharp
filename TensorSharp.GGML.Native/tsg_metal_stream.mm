// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_metal_stream.h. Uses ggml-metal's unchanged device and op-encoder helpers at the build revision.
#include "tsg_metal_stream.h"
#include "ggml_ops_internal.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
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
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <time.h>
#include <utility>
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
        double before = 0, wall = 0, wall_min = 1e30, host = 0, ggml = 0, wait = 0, cpu = 0, busy = 0, span = 0, gaps = 0, starved = 0,
               first_commit = 0, first_start = 0, tail = 0, scheduling = 0, buffers = 0, stretches = 0, own = 0;
        std::map<std::string, std::array<double, 3>> labels;   // command buffers, device seconds, idle seconds before
    };

    // One graph's submitted work.
    struct Graph
    {
        std::vector<Sent> sent;   // its command buffers, in order
        std::vector<id> kept;     // what they read and nobody else holds any more (metal_stream_keep)
        std::uint64_t ends = 0;   // left queued: what the order event has when it ended
        bool fails = false;       // counts as failed (TSGgml_TestFailQueuedRuns)
        // The diagnostic's view of it.
        std::string key;
        double before = 0, began = 0, cpu_began = 0, cpu_encoded = 0, encoded_at = 0, in_ggml = 0;
        int stretches = 0, own = 0;
    };

    struct Stream
    {
        std::mutex mu;
        ggml_metal_device_t device = nullptr;   // the open stream's (null: closed)
        id<MTLCommandBuffer> open = nil;
        Graph now;                              // the open graph's work, or the last one's
        std::vector<Graph> behind;              // graphs before it that ended without a wait: their last buffers may still run
        std::vector<std::function<bool()>> lands;   // what the next submission waits for (metal_stream_hold)
        int encoded = 0, budget = kFirstNodes;
        bool failed = false;                    // a command buffer of an earlier graph failed, and nobody was told yet
        bool pending = false;                   // `now` ended without a wait: its last buffers may still run
        tsg::StreamPlace place = tsg::StreamPlace::InTurn;   // the open graph's
        Graph held;                             // a graph encoded to be submitted behind the next one, which shares nothing with it:
        id<MTLCommandBuffer> back = nil;        // its command buffer, until then
        id<MTLEvent> turn = nil;                // what it waits for on the device: the end of the graph that goes ahead ...
        bool turned = false;                    // ... which has given it g_turns (two graphs that share nothing run at the same time)
        Graph behind_now;                       // the graph that was held back, once it was submitted behind `now` ...
        bool followed = false;                  // ... which it was: it stays queued when `now` is answered for
        id<MTLEvent> order = nil;               // given its next value (g_left) at the end of each graph left queued
        long graphs = 0;                        // the streams opened so far
        std::string label;                      // the next command buffer's (diagnostic level 2)
        std::map<std::string, Shape> shapes;
        double returned = 0;                    // when the last graph's caller went on (diagnostic)
    };
    Stream& stream() { static Stream s; return s; }

    // The last values of Stream::order and Stream::turn, which completion handlers read whoever holds the stream.
    std::atomic<std::uint64_t> g_left{0}, g_turns{0};

    std::atomic<int> g_queued_delay{0};        // metal_stream_delay_queued
    std::atomic<bool> g_queued_fails{false};   // TSGgml_TestFailQueuedRuns

    // Gives `event` its last value at the end of the command buffer, which is not submitted yet. Metal does not say whether one that
    // fails still does; what waits for the event would then never start, nor the host's wait for that ever end. A queue of its own
    // gives it the value then.
    void signal_at_end(id<MTLCommandBuffer> b, id<MTLEvent> event, const std::atomic<std::uint64_t>& value, bool fails = false)
    {
        if (!fails) [b encodeSignalEvent:event value:value.load()];
        const std::atomic<std::uint64_t>* last = &value;
        [b addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (!fails && done.status != MTLCommandBufferStatusError) return;
            id<MTLCommandBuffer> instead = [[done.device newCommandQueue] commandBuffer];
            [instead encodeSignalEvent:event value:last->load()];
            [instead commit];
        }];
    }

    int stats_level()
    {
        static const int level = [] {
            const char* v = std::getenv("TS_METAL_STREAM_STATS");
            return v != nullptr && v[0] >= '1' && v[0] <= '3' ? v[0] - '0' : 0;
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
            // A graph that is held back takes its place once it is submitted, and so does one that goes ahead of it: whoever
            // waits for the held one while the other is being encoded waits for that one alone.
            if (s.place == tsg::StreamPlace::InTurn) [s.open enqueue];
        }
        return s.open;
    }

    // Under s.mu, a graph held back: it is submitted, to start once the graph ahead of it has ended or, without one, at once.
    void release(Stream& s)
    {
        if (!std::exchange(s.turned, false))
        {
            id<MTLCommandBuffer> go = [s.back.commandQueue commandBufferWithUnretainedReferences];
            signal_at_end(go, s.turn, g_turns);
            [go commit];
        }
        [s.back commit];
        s.held.sent.push_back({ s.back, stats_level() != 0 ? uptime() : 0.0, "held back" });
        s.back = nil;
        if (s.pending)
        {
            s.behind_now = std::exchange(s.held, Graph{});
            s.followed = true;
        }
        else
            s.behind.push_back(std::exchange(s.held, Graph{}));
    }

    // Under s.mu.
    void submit(Stream& s)
    {
        if (s.open == nil) return;
        // An enqueued command buffer holds up the queue until it is committed: it goes even where its bytes did not come.
        for (std::function<bool()>& land : s.lands)
            if (!land()) s.failed = true;
        s.lands.clear();
        [s.open commit];
        s.now.sent.push_back({ s.open, stats_level() != 0 ? uptime() : 0.0, std::move(s.label) });
        s.label.clear();
        s.open = nil;
        s.encoded = 0;
        s.budget = kNodes;
    }

    // Under s.mu.
    void count(Stream& s, int nodes)
    {
        s.encoded += nodes;
        if (s.place == tsg::StreamPlace::Held) return;   // in one piece, at its end
        if (s.encoded >= s.budget || stats_level() >= 2) submit(s);
    }

    // Under s.mu, the graph's command buffers complete: the diagnostic's sums and its lines. `cpu`: the calling thread's time
    // since the graph began.
    void note(Stream& s, const Graph& g, double done, double cpu)
    {
        if (g.sent.empty() || g.key.empty()) return;
        Shape& a = s.shapes[g.key];
        if (++a.seen <= 2) return;   // a shape's first graphs compile pipelines
        const double wall = done - g.began;
        double busy = 0, gaps = 0, starved = 0, scheduling = 0, end = 0;
        for (std::size_t i = 0; i < g.sent.size(); i++)
        {
            id<MTLCommandBuffer> b = g.sent[i].buffer;
            const double from = b.GPUStartTime, to = b.GPUEndTime, gap = i > 0 ? std::max(0.0, from - end) : 0.0;
            busy += to - from;
            gaps += gap;
            if (i > 0) starved += std::max(0.0, g.sent[i].committed - end);
            scheduling += b.kernelEndTime - b.kernelStartTime;
            if (stats_level() >= 2)
            {
                auto& l = a.labels[g.sent[i].label];
                l[0] += 1;
                l[1] += to - from;
                l[2] += gap;
            }
            end = to;
        }
        const double start = g.sent.front().buffer.GPUStartTime;
        a.n++;
        a.before += g.before;
        a.wall += wall;
        a.wall_min = std::min(a.wall_min, wall);
        a.host += g.encoded_at - g.began;
        a.ggml += g.in_ggml;
        a.wait += done - g.encoded_at;
        a.cpu += cpu;
        a.busy += busy;
        a.span += end - start;
        a.gaps += gaps;
        a.starved += starved;
        a.first_commit += g.sent.front().committed - g.began;
        a.first_start += start - g.began;
        a.tail += done - end;
        a.scheduling += scheduling;
        a.buffers += static_cast<double>(g.sent.size());
        a.stretches += g.stretches;
        a.own += g.own;
        if (a.n % 16 != 0) return;
        const double ms = 1e3 / static_cast<double>(a.n), per = 1.0 / static_cast<double>(a.n);
        std::fprintf(stderr, "[metal stream] %s: n=%ld before %.2f wall %.2f (min %.2f) ms | host %.2f (ggml %.2f in %.0f stretches, the rest for %.0f "
                             "kernels) wait %.2f cpu %.2f | %.0f buffers: device busy %.2f span %.2f idle %.2f (waiting for the host %.2f) "
                             "first commit %.2f first start %.2f tail %.2f scheduling %.2f\n",
                     g.key.c_str(), a.n, a.before * ms, a.wall * ms, a.wall_min * 1e3, a.host * ms, a.ggml * ms, a.stretches * per, a.own * per,
                     a.wait * ms, a.cpu * ms, a.buffers * per, a.busy * ms, a.span * ms, a.gaps * ms, a.starved * ms, a.first_commit * ms,
                     a.first_start * ms, a.tail * ms, a.scheduling * ms);
        if (stats_level() < 2) return;
        std::vector<std::pair<double, std::string>> order;
        for (const auto& [name, l] : a.labels) order.emplace_back(-l[1], name);
        std::sort(order.begin(), order.end());
        for (std::size_t i = 0; i < order.size() && i < (stats_level() == 3 ? 80 : 24); i++)
        {
            const auto& l = a.labels[order[i].second];
            std::fprintf(stderr, "[metal stream]   %s | %s: %.1f a graph, %.1f us each on the device (%.2f ms a graph), %.1f us idle before\n",
                         g.key.c_str(), order[i].second.c_str(), l[0] * per, l[1] / l[0] * 1e6, l[1] * ms, l[2] / l[0] * 1e6);
        }
    }

    // Waits for the graph's command buffers and answers whether the device ran them all.
    bool ran(const Graph& g)
    {
        // Metal starts a queue's command buffers in order; that the last one completed is not documented to mean that the ones
        // before it did (a commit's fold shares no buffer with the graph behind it), so each is waited for: at once where it did.
        for (const Sent& sent : g.sent) [sent.buffer waitUntilCompleted];
        bool ok = true;
        for (const Sent& sent : g.sent)
        {
            if (sent.buffer.status != MTLCommandBufferStatusError && !g.fails) continue;
            const char* why = sent.buffer.error ? sent.buffer.error.localizedDescription.UTF8String : "?";
            if (g.ends == 0)
                std::fprintf(stderr, "[metal stream] a command buffer failed: %s\n", why);
            else
            {
                // The states that a graph left queued was to write are wrong now, and whoever finds out is not whom they belong to:
                // the backend has failed, as it has when a command buffer of ggml-metal's own does.
                GGML_LOG_ERROR("metal stream: a command buffer left queued failed with status %d: %s\n", static_cast<int>(sent.buffer.status), why);
                tsg::g_backend_compute_failed.store(true, std::memory_order_release);
            }
            ok = false;
        }
        return ok;
    }

    // Under s.mu: `ran` for the graphs before `now` that ended without a wait.
    void settle_behind(Stream& s)
    {
        for (const Graph& g : s.behind)
        {
            if (!ran(g)) s.failed = true;
            if (stats_level() != 0 && !g.sent.empty())
                note(s, g, std::max(g.encoded_at, static_cast<double>(g.sent.back().buffer.GPUEndTime)), g.cpu_encoded - g.cpu_began);
        }
        s.behind.clear();
    }

    // Under s.mu: `ran` for every graph, and for a failure nobody was told of yet.
    bool settle(Stream& s)
    {
        settle_behind(s);
        const bool ok = ran(s.now) && !s.failed;
        if (stats_level() != 0) note(s, s.now, uptime(), thread_cpu() - s.now.cpu_began);
        s.now = s.followed ? std::exchange(s.behind_now, Graph{}) : Graph{};
        s.pending = std::exchange(s.followed, false);   // the graph behind it may still run
        s.failed = false;
        if (stats_level() != 0) s.returned = uptime();
        return ok;
    }
}

namespace tsg
{
int metal_stream_stats() { return stats_level(); }

bool metal_stream_begin(ggml_backend* backend, const ggml_cgraph* graph, const char* tag, StreamPlace place)
{
    // TS_METAL_STREAM=0 submits every stretch and kernel by itself (measurements).
    static const bool off = [] { const char* v = std::getenv("TS_METAL_STREAM"); return v != nullptr && v[0] == '0'; }();
    if (off || backend == nullptr || !ggml_backend_is_metal(backend)) return false;
    Stream& s = stream();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.device != nullptr) return false;
    // A graph that ended without a wait runs ahead of this one in the queue, and this one's answer covers it. (A caller that
    // only ever queues would never be answered: those graphs are waited for here.)
    if (s.behind.size() >= 8)
    {
        @autoreleasepool { settle_behind(s); }
    }
    if (s.back != nil && place != StreamPlace::Ahead)
    {
        @autoreleasepool { release(s); }
    }
    if (s.pending) s.behind.push_back(std::move(s.now));
    if (s.followed) s.behind.push_back(std::move(s.behind_now));
    s.now = s.behind_now = Graph{};
    s.pending = s.followed = false;
    s.place = place;
    s.lands.clear();
    s.device = static_cast<ggml_metal_device_t>(ggml_backend_get_device(backend)->context);
    s.graphs++;
    s.encoded = 0;
    s.budget = kFirstNodes;
    s.label.clear();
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
        s.now.key = std::string(tag != nullptr ? tag : "graph") + " nodes=" + std::to_string(n) + " kb=" + std::to_string(bytes >> 10);
        s.now.began = uptime();
        s.now.before = s.returned > 0 ? s.now.began - s.returned : 0.0;   // the host's time since the graph before it
        s.now.cpu_began = thread_cpu();
    }
    ggml_metal_device_rsets_keep_alive(s.device);   // the buffers stay wired, as for ggml-metal's own graphs
    std::uint64_t ends = 0;
    for (const Graph& g : s.behind)
        if (g.sent.empty() || g.sent.back().buffer.status != MTLCommandBufferStatusError) ends = std::max(ends, g.ends);   // (one that failed ends no more)
    @autoreleasepool
    {
        if (ends != 0) [buffer(s) encodeWaitForEvent:s.order value:ends];
        if (place == StreamPlace::Held)
        {
            if (s.turn == nil) s.turn = [buffer(s).device newEvent];
            [buffer(s) encodeWaitForEvent:s.turn value:++g_turns];
        }
    }
    return true;
}

bool metal_stream_held()
{
    Stream& s = stream();
    std::lock_guard<std::mutex> lock(s.mu);
    return s.back != nil;
}

void metal_stream_release()
{
    Stream& s = stream();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool { if (s.back != nil) release(s); }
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

void metal_stream_keep(void* object)
{
    Stream& s = stream();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.device != nullptr && object != nullptr) s.now.kept.push_back((__bridge id) object);
}

void metal_stream_label(const char* what)
{
    if (stats_level() < 2) return;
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
            if (stats_level() >= 2 && s.label.empty())
            {
                // One node by itself is named with its shapes, a few by their operations, anything longer is "ggml".
                const ggml_tensor* only = nullptr;
                std::string all = "ggml";
                int work = 0;
                for (int i = i0; i < i1; i++)
                {
                    const ggml_tensor* t = ggml_graph_node(graph, i);
                    if (is_view(t) || ggml_is_empty(t)) continue;
                    work++;
                    only = t;
                    all += std::string(" ") + ggml_op_desc(t);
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
                    s.label = work == 0 ? "ggml (views)" : work <= 16 ? all : "ggml 17+ nodes";
            }
            count(s, i1 - i0);
            i0 = i1;
        }
    }
    if (stats_level() != 0)
    {
        s.now.in_ggml += uptime() - began;
        s.now.stretches++;
    }
    if (!ok) set_last_error("metal stream: ggml-metal could not encode a node");
    return ok;
}

void metal_stream_encoded(int nodes)
{
    Stream& s = stream();
    std::lock_guard<std::mutex> lock(s.mu);
    if (stats_level() != 0) s.now.own += nodes;
    @autoreleasepool { count(s, nodes); }
}

void metal_stream_submit(bool wait)
{
    Stream& s = stream();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool
    {
        submit(s);
        if (!wait) return;
        for (const Graph& g : s.behind)
            for (const Sent& sent : g.sent) [sent.buffer waitUntilCompleted];
        for (const Sent& sent : s.now.sent) [sent.buffer waitUntilCompleted];
    }
}

void metal_stream_hold(std::function<bool()> land)
{
    Stream& s = stream();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool { submit(s); }
    s.lands.push_back(std::move(land));
    s.budget = kFirstNodes;   // the bytes may be there by then: the device goes on early
}

bool metal_host_visible(const ggml_tensor* tensor)
{
    if (tensor == nullptr || tensor->buffer == nullptr) return false;
    ggml_backend_dev_t device = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer));
    return device != nullptr && ggml_backend_dev_backend_reg(device) == ggml_backend_metal_reg()
        && ggml_metal_buffer_is_shared(static_cast<ggml_metal_buffer_t>(tensor->buffer->context));
}

void metal_stream_delay_queued(int milliseconds) { g_queued_delay.store(milliseconds, std::memory_order_relaxed); }

void metal_stream_delay()
{
    const int ms = g_queued_delay.load(std::memory_order_relaxed);
    if (ms <= 0) return;
    Stream& s = stream();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.device == nullptr) return;
    @autoreleasepool
    {
        id<MTLCommandBuffer> b = buffer(s);
        id<MTLSharedEvent> event = [b.device newSharedEvent];
        [b encodeWaitForEvent:event value:1];
        [b addCompletedHandler:^(id<MTLCommandBuffer>) { (void) event; }];   // the buffer keeps no reference of its own
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, ms * static_cast<int64_t>(NSEC_PER_MSEC)),
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{ event.signaledValue = 1; });
    }
}

bool metal_stream_end(bool wait, bool leave)
{
    Stream& s = stream();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool
    {
        if (leave && !wait && s.device != nullptr)
        {
            id<MTLCommandBuffer> last = buffer(s);
            if (s.order == nil) s.order = [last.device newEvent];
            s.now.ends = ++g_left;
            s.now.fails = g_queued_fails.load(std::memory_order_relaxed);
            signal_at_end(last, s.order, g_left, s.now.fails);
            if (s.place == StreamPlace::Held)
            {
                s.held = std::exchange(s.now, Graph{});
                s.back = std::exchange(s.open, nil);
                s.device = nullptr;
                return true;
            }
        }
        if (s.place == StreamPlace::Ahead && s.back != nil && !std::exchange(s.turned, true)) signal_at_end(buffer(s), s.turn, g_turns);
        submit(s);
        s.device = nullptr;
        if (stats_level() != 0)
        {
            s.now.encoded_at = s.returned = uptime();
            s.now.cpu_encoded = thread_cpu();
        }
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

void metal_stream_settle()
{
    Stream& s = stream();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool
    {
        if (s.back != nil) release(s);
        settle_behind(s);
        if (!s.pending) return;
        bool ok = true;
        while (s.pending) ok = settle(s) && ok;
        s.failed = !ok;
    }
}

void metal_stream_reset()
{
    metal_stream_settle();
    Stream& s = stream();
    std::lock_guard<std::mutex> lock(s.mu);
    s.failed = false;
}

bool metal_stream_zero(ggml_backend* backend, ggml_tensor* const* tensors, int count)
{
    if (count <= 0) return true;
    for (int i = 0; i < count; i++)
        if (!metal_host_visible(tensors[i]) || ggml_nbytes(tensors[i]) % 4 != 0) return false;
    if (!metal_stream_begin(backend, nullptr, "zeroed states")) return false;
    metal_stream_delay();   // (tests)
    {
        Stream& s = stream();
        std::lock_guard<std::mutex> lock(s.mu);
        @autoreleasepool
        {
            id<MTLBlitCommandEncoder> encoder = [buffer(s) blitCommandEncoder];
            for (int i = 0; i < count; i++)
            {
                const ggml_metal_buffer_id at = ggml_metal_buffer_get_id(static_cast<ggml_metal_buffer_t>(tensors[i]->buffer->context), tensors[i]);
                [encoder fillBuffer:(__bridge id<MTLBuffer>) at.metal range:NSMakeRange(at.offs, ggml_nbytes(tensors[i])) value:0];
            }
            [encoder endEncoding];
        }
    }
    metal_stream_encoded(1);
    return metal_stream_end(/*wait =*/ false, /*leave =*/ true);
}

bool metal_stream_copy(ggml_backend* backend, const StreamRun* runs, std::size_t count)
{
    if (count == 0) return true;
    if (!metal_stream_begin(backend, nullptr, "copied slot")) return false;
    {
        Stream& s = stream();
        std::lock_guard<std::mutex> lock(s.mu);
        @autoreleasepool
        {
            const auto at = [](const ggml_tensor* t) { return ggml_metal_buffer_get_id(static_cast<ggml_metal_buffer_t>(t->buffer->context), t); };
            id<MTLBlitCommandEncoder> encoder = [buffer(s) blitCommandEncoder];
            for (std::size_t i = 0; i < count; i++)
            {
                const StreamRun& run = runs[i];
                const ggml_metal_buffer_id to = at(run.to);
                if (run.from == nullptr)
                {
                    [encoder fillBuffer:(__bridge id<MTLBuffer>) to.metal range:NSMakeRange(to.offs + run.to_offset, run.bytes) value:0];
                    continue;
                }
                const ggml_metal_buffer_id from = at(run.from);
                [encoder copyFromBuffer:(__bridge id<MTLBuffer>) from.metal
                           sourceOffset:from.offs + run.from_offset
                               toBuffer:(__bridge id<MTLBuffer>) to.metal
                      destinationOffset:to.offs + run.to_offset
                                   size:run.bytes];
            }
            [encoder endEncoding];
        }
    }
    metal_stream_encoded(1);
    return metal_stream_end();
}
} // namespace tsg

// Tests: with `on`, the graphs left queued from here on count as failed on the device, and do not tell the one behind them that they
// ended; without, the failure they left is forgotten, the backend being well.
TSG_EXPORT void TSGgml_TestFailQueuedRuns(int on)
{
    g_queued_fails.store(on != 0, std::memory_order_relaxed);
    if (on != 0) return;
    tsg::host_read_barrier();
    tsg::metal_stream_reset();
    tsg::forget_backend_failure();
}
