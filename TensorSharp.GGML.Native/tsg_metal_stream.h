// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// One graph's work on ggml_metal in shared command buffers: ggml's own nodes, encoded by ggml-metal's unchanged op encoder
// (ggml_metal_op_init on a command buffer of the caller's, as ggml-metal's graph compute uses it), and TensorSharp's kernels
// for the nodes between them (tsg_metal_w4a8.h, tsg_metal_graph_ops.h). Submitting every stretch and every kernel by itself
// leaves the GPU idle between command buffers: a 16-token verify step of Muse-Glimmer 1.5 30B is some 420 of them, 22 of its
// 87 ms on an M5 Pro. The encoders follow each other in graph order, and the buffers' hazard tracking orders their work.
//
// A graph opens the stream (metal_stream_begin), its nodes encode in order, and metal_stream_end submits the rest and answers
// whether the device ran all of it. A command buffer is submitted every few hundred nodes (a long stretch of ggml's nodes in
// several, as ggml-metal's own graph compute does), so the device works while the next ones are encoded.
//
// A graph may also be left queued (metal_stream_end's `leave`): the next one then starts on the device when it has ended, and
// whoever waits first answers for both. An event orders the two, not the hazard tracking: that follows Metal's buffer objects,
// and the same state may be bound through several of them over the same pages.
//
// And it may be held back (StreamPlace::Held) for the next graph to go ahead of it, where the two share nothing: the commit of
// a verify window goes behind the draft of the next one. The device then folds states while the host takes the proposals and
// encodes the next window, where it had folded them while the draft could have run, and then waited for the host. (Without
// an event of its own it would run beside the draft and slow it by as much as it takes.)
#pragma once

#include <functional>

struct ggml_backend;
struct ggml_cgraph;
struct ggml_tensor;

namespace tsg
{
// Where a graph goes on the device: behind all that was begun before it; ahead of the work that is held back, with which it
// shares nothing; or held back itself (one small graph that ends with `leave`), encoded but not submitted.
enum class StreamPlace { InTurn, Ahead, Held };

// Opens the stream for one graph on this Metal backend. False (another graph holds it, or no Metal device): the graph's
// nodes then submit on their own. `graph` and `tag` name the graph in the diagnostic (metal_stream_stats). A graph that ended
// without a wait may still run: this one's work goes behind it.
bool metal_stream_begin(ggml_backend* backend, const ggml_cgraph* graph = nullptr, const char* tag = nullptr, StreamPlace place = StreamPlace::InTurn);
bool metal_stream_active();

// Whether a graph is held back, and its submission: right behind the next graph that is begun Ahead, or here, or before
// anything else that begins a graph in the stream or waits for its work.
bool metal_stream_held();
void metal_stream_release();

// The number of the graph the open stream holds (each metal_stream_begin counts one); 0 without an open stream. What a kernel
// left in a buffer of its own for a later node of the same graph is known by it.
long metal_stream_graph();

// The command buffer the next encoder goes in (an id<MTLCommandBuffer>, kept by the stream; references are not retained:
// what an encoder binds lives until the stream's work is done). The caller ends its encoder before anyone else encodes.
void* metal_stream_buffer();

// Keeps a Metal object (an id<MTLBuffer>) until the open stream's graph has run: one its encoders bound and that its owner
// replaces meanwhile. Nothing to do without a stream, whose command buffers alone keep no references.
void metal_stream_keep(void* object);

// ggml's nodes [from, to) of the graph. False (with the last error) when they could not be encoded.
bool metal_stream_ggml(ggml_cgraph* graph, int from, int to);

// `nodes` of the graph were encoded in the open command buffer by the caller, whose encoder has ended.
void metal_stream_encoded(int nodes);

// The encoder that consecutive nodes of TensorSharp's own share, in the open stream or in command buffers of its own
// (tsg_metal_encoder.h). metal_nodes_flush ends it, before anyone else encodes; metal_nodes_finish also waits for what it
// submitted outside a stream: false when a command buffer of it failed on the device since the last call.
void metal_nodes_flush();
bool metal_nodes_join();   // whether ggml's nodes of a stream's graph go into that encoder too (TS_METAL_PHASES=0: into encoders of their own)
bool metal_nodes_ggml(ggml_backend* backend, ggml_cgraph* graph, int from, int to);   // its nodes [from, to); false, with the error set, where one could not be encoded
void metal_nodes_name(std::string what);   // the diagnostic's level 3: what the kernels encoded next are called
void metal_nodes_kind(int kind);           // another node is encoded next, of that kind: its kernels keep their order among themselves
long metal_nodes_count(int which);         // 0 the kernels encoded so far, 1 the phases they ran in, 2 those that bound memory they had not named
bool metal_nodes_finish();

// Submits what is encoded; waits for it, too, with `wait` (the stream stays open).
void metal_stream_submit(bool wait);

// Submits what is encoded, and what is encoded from here on only once `land` returned (called once, right before the next
// command buffer is submitted): the bytes the coming nodes read are written by then, while the device runs the nodes before
// them. A `land` that returns false fails the graph.
void metal_stream_hold(std::function<bool()> land);

// Submits the rest and closes the stream. With `wait` it waits for the device and answers whether every command buffer
// ran, those of graphs before it that ended without a wait too; without it the device may still be working when this returns
// (true), and metal_stream_wait gives the answer: what the caller queues on the backend meanwhile (the graph's result reads)
// runs behind the stream's work, and one wait covers both.
// `leave` (without `wait`): the caller returns with the work queued, and the next stream's graph waits for it on the device.
bool metal_stream_end(bool wait = true, bool leave = false);

// Waits for the work of the streams that ended without a wait; false when a command buffer of it failed on the device.
// True at once when nothing is pending. What had been held back for the last of them to go ahead stays queued behind it: the
// next answer covers it.
bool metal_stream_wait();

// The tensor's bytes are the host's memory too, so a write to them submits nothing: what `land` may write.
bool metal_host_visible(const ggml_tensor* tensor);

// Waits for that work without an answer: a failure stays for the next graph's (the drain behind host_read_barrier). One of a graph
// left queued is the backend's as well (TSGgml_HasBackendFailure), since the states it was to write are not the next graph's.
void metal_stream_settle();

// The same, and nobody is told of a failure any more: the backend it was on is given back.
void metal_stream_reset();

// Zeroes the tensors on the device and returns with that work queued, as a graph ended with `leave`: the next stream's graph
// runs behind it, metal_stream_wait and metal_stream_settle wait for it. False (nothing done) where the stream does not open or
// a tensor is no whole number of words.
bool metal_stream_zero(ggml_backend* backend, ggml_tensor* const* tensors, int count);

// A run of bytes from one tensor's buffer to another's, or zeros where there is no `from`. Offsets and lengths in whole words.
struct StreamRun
{
    const ggml_tensor* from;
    std::size_t from_offset;
    const ggml_tensor* to;
    std::size_t to_offset;
    std::size_t bytes;
};

// Copies the runs on the device, behind the work queued before them, and waits for all of it. False when the stream does not open
// (nothing was done), or when the device failed.
bool metal_stream_copy(ggml_backend* backend, const StreamRun* runs, std::size_t count);

// Tests: a graph ended without a wait (TSGgml_GraphRunQueued) first makes the device wait this long, so that host code which
// reads its results without waiting for it reads the old ones. 0: as submitted.
void metal_stream_delay_queued(int milliseconds);
void metal_stream_delay();

// TS_METAL_STREAM_STATS (a diagnostic; 0 without it): 1 = a line a graph shape with the host's and the device's share of a
// graph (running means, every 16 graphs); 2 = also a command buffer for every stretch and kernel, so that the device's time
// is known for each (metal_stream_label names the kernel of the next one). Level 2 changes the timing it measures.
int metal_stream_stats();
void metal_stream_label(const char* what);
} // namespace tsg
