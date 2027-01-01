// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// The generic graph: managed code emits a model's whole forward as ggml nodes, one call per
// node, and runs it as ONE graph. This replaces the per-family fused graphs (one hand-written
// C++ file per family and per mode): a family describes its layers once, in managed code,
// against these ops, and every family and placement gets whole-graph execution.
//
// Leaves are bound by role:
//   WEIGHT - read-only host bytes; bound to the cached device copy keyed by the host pointer
//            (uploaded once), wrapped zero-copy where the device can, or uploaded per run.
//   STATE  - read-write host bytes the graph updates in place (KV caches, recurrent states).
//            Bound like a weight but with compute usage; a STATE leaf that had to be uploaded
//            is downloaded after the run, so its writes are never lost.
//   INPUT  - per-run values (token ids, positions, masks, write indices), uploaded each run.
// A graph keeps its own allocator, so a decode graph is replayed with new inputs and no
// rebuild while its structure and its leaves' host pointers stay the same (the caller keys
// its graph cache on both).
//
// Upstream ggml is used unchanged; everything here is TensorSharp-owned.

#include "ggml_ops_internal.h"
#include "ggml_ops_bonsai.h"
#include "ggml_ops_cpu_graph.h"
#include "ggml_ops_graph_optimize.h"
#include "ggml_ops_transformer_common.h"
#include "ggml_ops_precision_policy.h"
#include "ggml_ops_dit_offload.h"
#include "tsg_int4_groups.h"
#include "tsg_int8_rot.h"
#include "tsg_delta_product.h"
#include "tsg_grouped_products.h"
#include "tsg_routed_experts.h"
#include "tsg_wide_residual.h"
#if defined(TSG_GGML_USE_METAL)
#include "tsg_metal_w8a8.h"
#include "tsg_metal_w4a8.h"
#include "tsg_metal_kq.h"
#include "tsg_metal_step.h"
#include "tsg_metal_few_rows.h"
#include "tsg_metal_int8_rows.h"
#include "tsg_metal_prompt_experts.h"
#include "tsg_metal_stream.h"
#include "tsg_metal_gqa_attn.h"
#include "tsg_metal_dit_segments.h"
#include "tsg_metal_graph_ops.h"
#include "tsg_metal_gdn_step.h"
#include "tsg_metal_step_attn.h"
#include "tsg_metal_draft.h"
#include "tsg_metal_full_attn.h"
#include "tsg_metal_prompt_attn.h"
#include "tsg_metal_prompt_picks.h"
#include "tsg_metal_decode_attn.h"
#include "tsg_gdn_batch.h"
#endif
#include "ggml_h3_attention.h"
#include "ggml_h3_upload.h"
#include "ggml-alloc.h"
#include "ggml-impl.h"
#include "ggml_ops_dsv4_fused.h"
#include "ggml_ops_attention_precision.h"
#include "ggml_ops_matmul_precision.h"
#include "tsg_rowinv.h"
#include "tsg_cuda_resident_copy.h"
#include "tsg_inkling_fused.h"
#if defined(TSG_GGML_USE_CUDA)
#include "tsg_cuda_int4_groups.h"
#include "tsg_cuda_int8_rot.h"
#include "tsg_cuda_graph_keys.h"
#include "tsg_gdn_batch.h"
#include "tsg_shared_expert_overlap.h"
#include "tsg_cuda_hc_read.h"
#include "tsg_gdn_shared_projection.h"
#include "tsg_cuda_q6_greedy_screen.h"
#include "tsg_decode_attention.h"
#include "tsg_qsa_keys.h"
#include "tsg_kv_store_batch.h"
#include "tsg_cuda_greedy_head.h"
#include "tsg_ple_uva.h"
#include "tsg_gdn_prefill.h"
#include "tsg_dflash_top16.h"
#include "tsg_q4_expert_down.h"

void tsg_cuda_byte_lookup(ggml_tensor* dst, ggml_backend_t backend);
#endif
#include <deque>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <tuple>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(TSG_GGML_USE_METAL)
#include "tsm/tsm_moe.h"
#endif
#include "tsg_graph_ops.g.h"

TSG_EXPORT int TSGgml_DeviceMemoryInfo(int64_t* free_bytes, int64_t* total_bytes);
TSG_EXPORT long long TSGgml_ReleaseKeptArenas();

using namespace tsg;

#if defined(TSG_GGML_USE_CUDA)
// A stage's kept rows on another device (ggml_ops_dsv4_fused.cu): copied behind the source stream, bound into a graph's input
// on its stream, read back, released.
void* tsg_cuda_rows_hand_off(ggml_backend_t src_backend, const ggml_tensor* src, ggml_backend_t dst_backend, int* path);
bool tsg_cuda_rows_bind(void* rows, ggml_backend_t dst_backend, ggml_tensor* leaf);
void tsg_cuda_rows_download(void* rows, void* host, size_t bytes);
void tsg_cuda_rows_free(void* rows);
void* tsg_cuda_upload_fence(ggml_backend_t backend, void* fence);
void tsg_cuda_fence_wait(void* fence);
void tsg_cuda_fence_free(void* fence);
void tsg_cuda_oneshot_mark(ggml_backend_t backend);
void tsg_cuda_oneshot_wait(ggml_backend_t backend);
size_t tsg_cuda_stage_staging_cap_for_tests(size_t bytes);
void tsg_cuda_stage_staging_census(long long* held, long long* most, long long* sliced);
#endif

namespace
{
    // Device rows a later graph's input takes on its device (TSGgml_DeviceRowsRegister): by the host bytes that stand for them
    // (the managed tensor of the handed rows), so a run's input naming those bytes copies the rows device to device instead.
    std::mutex g_device_rows_mu;
    std::unordered_map<const void*, void*> g_device_rows;

    void* device_rows_for(const void* host)
    {
        if (host == nullptr) return nullptr;
        std::lock_guard<std::mutex> lk(g_device_rows_mu);
        auto it = g_device_rows.find(host);
        return it == g_device_rows.end() ? nullptr : it->second;
    }

    // ggml_vulkan's handed rows: a stage's kept output read once from its device into host memory that is reused from one
    // hand-off to the next, which the next stage's graph uploads as its input. ggml-vulkan copies between two devices only
    // through the host, and before this the rows went through the plan's managed output, a clone and a fresh host tensor
    // (GLM-5.3 Flash over four A40s: 17-26 ms a boundary for a ~512-row prompt's 34 MB, against 0.1 ms on ggml_cuda).
    struct HostRows
    {
        std::unique_ptr<std::uint8_t[]> data;
        std::size_t capacity = 0;
        std::size_t bytes = 0;
    };

    std::mutex g_host_rows_mu;
    std::vector<HostRows*> g_host_rows_free;   // released, kept for the next hand-offs (no page faults on reuse)
    std::size_t g_host_rows_free_bytes = 0;
    constexpr std::size_t kHostRowsKeepBytes = std::size_t(256) << 20;

    HostRows* host_rows_take(std::size_t bytes)
    {
        {
            std::lock_guard<std::mutex> lk(g_host_rows_mu);
            auto best = g_host_rows_free.end();
            for (auto it = g_host_rows_free.begin(); it != g_host_rows_free.end(); ++it)
                if ((*it)->capacity >= bytes && (best == g_host_rows_free.end() || (*it)->capacity < (*best)->capacity)) best = it;
            if (best != g_host_rows_free.end())
            {
                HostRows* r = *best;
                g_host_rows_free.erase(best);
                g_host_rows_free_bytes -= r->capacity;
                r->bytes = bytes;
                return r;
            }
        }
        auto* r = new HostRows();
        r->capacity = (bytes + (std::size_t(1) << 20) - 1) & ~((std::size_t(1) << 20) - 1);
        r->data.reset(new std::uint8_t[r->capacity]);
        r->bytes = bytes;
        return r;
    }

    void host_rows_release(HostRows* r)
    {
        if (r == nullptr) return;
        std::lock_guard<std::mutex> lk(g_host_rows_mu);
        // Kept up to a bound: the largest go first when it is passed (a long prompt's rows are not held for short ones).
        g_host_rows_free.push_back(r);
        g_host_rows_free_bytes += r->capacity;
        while (g_host_rows_free_bytes > kHostRowsKeepBytes && !g_host_rows_free.empty())
        {
            auto largest = std::max_element(g_host_rows_free.begin(), g_host_rows_free.end(),
                [](const HostRows* x, const HostRows* y) { return x->capacity < y->capacity; });
            g_host_rows_free_bytes -= (*largest)->capacity;
            delete *largest;
            g_host_rows_free.erase(largest);
        }
    }

}

namespace
{
    enum TsgLeafRole : int
    {
        LEAF_WEIGHT = 0,
        LEAF_STATE = 1,
        LEAF_INPUT = 2,
        LEAF_OVERWRITTEN_STATE = 3,
    };

    // The op codes, their operand / parameter slots and the schema hash are generated from
    // TensorSharp.Core/Graph/Schema/graph-ops.json (tsg_graph_ops.g.h, shared with TensorSharp.Graph.GraphOp and
    // TensorSharp.GGML.GgmlGraphOp).
    using namespace tsg::graph_schema;

    struct Leaf
    {
        ggml_tensor* tensor;
        void* data;
        std::size_t bytes;
        int role;
        bool uploaded;   // bound to compute memory: uploaded every run (and downloaded after, for STATE)
        bool host_only = false;                        // read from host memory at a host-expert pause, never bound
        bool repacked = false;                         // ggml-cpu: bound to its CPU_REPACK copy (ggml_ops_cpu_graph.h)
        bool overwritten = false;                      // any bytes read from this state are written by the graph first
        bool packed = false;                           // products read its packed INT4 copy (tsg_int4_groups.h): bound only for other readers
    };

    struct CausalMask
    {
        ggml_tensor* tensor;
        int start;
        int floor;
        int block_size;
    };

    struct Output
    {
        ggml_tensor* tensor;
        void* data;
        std::size_t bytes;
        // An I32 node (a top-k's ids): downloaded as is, then written over as F32 values (int_outputs_to_float).
        bool ints = false;
        // Left on the device by the runs (TSGgml_GraphKeepOutputs): a layer split's stage rows the next stage's graph takes
        // on its device (TSGgml_GraphHandOff), never downloaded.
        bool kept = false;
    };

    // A greedy head (OP_TOP_K with ip[1] = 1: GraphCapabilities.GreedyIdOutputs): each row's largest logit, a tie to the
    // lowest id, written to the head's output as the id's F32 value - the host's argmax exactly (TokenSampler's ordered '>'
    // scan from the row's first value). ggml's top-k and argmax break ties in no defined order (ggml-cuda's argmax takes
    // any lane of a warp's maxima), so the device gives each row's kGreedyCandidates largest logits with their ids and the
    // row's sum, and the host takes the largest candidate of the lowest id. That is the argmax unless every candidate ties
    // the largest (another logit of that value may lie outside them) or the row holds a NaN or an infinity (its sum is not
    // finite; the host scan's NaN rule picks by position): such a row reads its logits and is scanned as the host scans.
    constexpr int kGreedyCandidates = 8;

    // OP_TOP_K with k = 1 over rows wider than this takes ggml_argmax (see the lowering): a vocabulary, not a router.
    constexpr std::int64_t kTopOneArgmaxColumns = 4096;

    // TS_TOP_K_MASK_UNORDERED=0 keeps a top-k mask's picks the descending argsort's (measuring, bisecting).
    bool top_k_mask_unordered_picks()
    {
        static const bool on = []() { const char* e = std::getenv("TS_TOP_K_MASK_UNORDERED"); return e == nullptr || std::strcmp(e, "0") != 0; }();
        return on;
    }

    struct GreedyHead
    {
        ggml_tensor* logits = nullptr;   // [vocab, rows] F32: kept to the end of the run for a row's full read
        ggml_tensor* mask = nullptr;     // [vocab] F32, -0 kept / -inf suppressed, added before the pick (null: none)
        ggml_tensor* ids = nullptr;      // [k, rows] I32: ggml_top_k (in no particular order)
        ggml_tensor* values = nullptr;   // [1, k, rows] F32: the logits at those ids
        ggml_tensor* sums = nullptr;     // [1, rows] F32: each row's raw sum (finite iff every logit is)
        ggml_tensor* result = nullptr;   // the node the program reads (its output takes the ids below instead)
        std::int64_t vocab = 0, rows = 0;
        int k = 0;
        float* out = nullptr;            // the output's host floats: one id a row
        std::vector<std::int32_t> host_ids;
        std::vector<float> host_values, host_sums, row, host_mask;
    };

    // Rows whose greedy id was read from their full logits (a tie of every candidate, or a NaN or infinity), for tests.
    std::atomic<std::int64_t> g_greedy_full_rows{0};
    std::atomic<std::int64_t> g_grouped_products{0}, g_expert_nodes{0};     // TSGgml_CudaStepNodes

    // The cgraph's slots: every tensor the context can hold (lowering emits several ggml tensors for one program
    // node - a tiered host-expert pause builds its hot part, about a dozen per MoE layer), plus leaves from other
    // contexts (tier copies). Sized from the program's node count alone, a 48-layer tiered prefill overflowed it.
    std::size_t graph_slots(int max_nodes) { return static_cast<std::size_t>(max_nodes) * 2 + 256; }

    // Fused regions (GraphFusion, TSGgml_GraphFusedBegin) that a backend's kernels compute in place of the region's ops, as nodes
    // of the graph built when the region opens.
    enum FusedKind
    {
        FUSED_GATED_RMS_NORM = 2,     // GraphFusion.GatedRmsNorm
        // Lowered on ggml_metal for a step of few rows (try_lower_step_experts), with the shared expert its SharedExpertGate adds.
        FUSED_ROUTED_EXPERTS = 4,     // GraphFusion.RoutedExperts
        FUSED_DELTA_NET_PROMPT = 5,   // GraphFusion.DeltaNetPrompt
        FUSED_HC_READ = 6,            // GraphFusion.HcRead
        FUSED_HC_SCATTER = 7,         // GraphFusion.HcScatter
        FUSED_HC_MIX = 8,             // GraphFusion.HcMix
        // Lowered on ggml_metal for a step of few rows whose experts are the device's (try_lower_picks).
        FUSED_MOE_SELECT = 10,        // GraphFusion.MoeSelect
        FUSED_SHARED_EXPERT_GATE = 12,// GraphFusion.SharedExpertGate
        FUSED_QSA_ATTENTION = 13,       // GraphFusion.QsaAttention
        // The diffusion-transformer kinds, served on ggml_cuda inside the graph (try_serve_in_graph): the DiT offload's
        // GGML_OP_CUSTOM nodes (ggml_ops_dit_offload.h) the run executes, in the graph allocator's memory.
        FUSED_SWIGLU_FFN = 3,         // GraphFusion.SwigluFfn (gate|up weight, BF16 or F16)
        FUSED_ADALN_MODULATE = 18,    // GraphFusion.AdaLnModulate
        FUSED_GATED_RESIDUAL = 19,    // GraphFusion.GatedResidual
        FUSED_TABLE_ROPE_QK_NORM = 20,// GraphFusion.TableRopeQkNorm (with its attention)
        FUSED_LORA_LINEAR = 21,       // GraphFusion.LoraLinear (Q4_K weight)
        // MiniMax-H3's ViT decoder (the image VAE), served on ggml_cuda in any program (h3_vit_decode's fused nodes): the
        // F16 products on cuBLAS, one cuDNN attention over a batch of tiles, the scaled residuals.
        FUSED_VIT_ATTENTION = 23,     // GraphFusion.VitAttention
        FUSED_SCALED_RESIDUAL = 24,   // GraphFusion.ScaledResidual (F16 weights)
        // Lowered on every backend (try_lower_dit_attention): MiniMax-H3's own attention nodes (h3_attend), in place of the
        // region's ops; inside a served TableRopeQkNorm it is part of that region.
        FUSED_DIT_ATTENTION = 22,     // GraphFusion.DitAttention
        // Lowered where it is measured to pay (try_lower_pair_rotary): one node of the DiT offload's on ggml_metal and, in a
        // WideTokenProducts program, on ggml_cuda, in place of the region's ops over rows of one value.
        FUSED_PAIR_ROTARY = 42,       // GraphFusion.PairRotary
        // Inkling 2's attention, served on ggml_cuda inside the graph (try_serve_inkling): a GGML_OP_CUSTOM node the
        // TensorSharp fused-op backend launches on the ggml-cuda stream (tsg_inkling_fused.h). Its region's ops are a
        // placeholder (the family emits it only where GraphCapabilities.RelativeBiasAttention says it is served), so a
        // region it cannot serve fails the build.
        FUSED_INKLING_ATTENTION = 30, // GraphFusion.InklingAttention
        // Inkling 2's small stages, served the same way where the kernels take the region's operands (try_serve_inkling_stage);
        // a region they do not take runs its ops.
        FUSED_INKLING_CLIP = 31,      // GraphFusion.InklingClip
        FUSED_INKLING_CONV = 32,      // GraphFusion.InklingConv
        FUSED_INKLING_MIX = 33,       // GraphFusion.InklingMix
        FUSED_INKLING_CONTROL = 34,   // GraphFusion.InklingControl
        FUSED_INKLING_ROUTE = 35,     // GraphFusion.InklingRoute
        FUSED_INKLING_SITU = 36,      // GraphFusion.InklingSitu
        FUSED_INKLING_EXPERT_SUM = 37,// GraphFusion.InklingExpertSum
        FUSED_INKLING_EXPERTS = 38,   // GraphFusion.InklingExperts
        FUSED_INKLING_CONV_BATCH = 39,// GraphFusion.InklingConvBatch
        FUSED_INKLING_DRAFT_PICK = 40,// GraphFusion.InklingDraftPick
        FUSED_INKLING_REL_TABLE = 41, // GraphFusion.InklingRelTable
        // A gated delta-net layer's decode step over several sequences, each on its own window and state, served on ggml_cuda
        // inside the graph (try_serve_gdn_decode, tsg_gdn_batch.h); a region the kernels do not take runs its ops.
        FUSED_DELTA_NET_DECODE_CONVS = 50, // GraphFusion.DeltaNetDecodeConvs
        FUSED_DELTA_NET_DECODE_SCANS = 51, // GraphFusion.DeltaNetDecodeScans
        FUSED_DELTA_NET_DECODE_ACTIVATED_CONVS = 52, // GraphFusion.DeltaNetDecodeActivatedConvs
        FUSED_DELTA_NET_DECODE_PACKED_SCANS = 53,    // GraphFusion.DeltaNetDecodePackedScans
        FUSED_SHARED_EXPERT_FORK = 58,              // GraphFusion.SharedExpertFork
        FUSED_SHARED_EXPERT_JOIN = 59,              // GraphFusion.SharedExpertJoin
        FUSED_BATCHED_DENSE_DECODE_ATTENTION = 54,  // GraphFusion.BatchedDenseDecodeAttention
        FUSED_BATCHED_QSA_KEYS = 55,                // GraphFusion.BatchedQsaKeys
        FUSED_BATCHED_DECODE_KV_STORES = 56,        // GraphFusion.BatchedDecodeKvStores
        FUSED_BATCHED_PLE_CONV = 57,                // GraphFusion.BatchedPleConv
        FUSED_PLE_UVA_LOOKUP = 60,                  // GraphFusion.PleUvaLookup
        FUSED_PREFILL_ROW_JOIN = 61,                // GraphFusion.PrefillRowJoin
        FUSED_DELTA_NET_PREFILL_SCANS = 62,         // GraphFusion.DeltaNetPrefillScans
        FUSED_PREFILL_CAUSAL_CONV_SILU = 63,         // GraphFusion.PrefillCausalConvSilu
        FUSED_HC_NORM = 64,                         // GraphFusion.HcNorm
        FUSED_MOE_WEIGHTED_REDUCE = 65,             // GraphFusion.MoeWeightedReduce
        FUSED_DFLASH_SELECTOR_TOP16 = 66,           // GraphFusion.DFlashSelectorTop16
        FUSED_HC_THIN_Q6_UP = 68,                  // GraphFusion.HcThinQ6Up
        FUSED_SHARED_GDN_DECODE_PROJECTIONS = 69,  // GraphFusion.SharedGdnDecodeProjections
        FUSED_SEQUENCE_ROW_WRITES = 74,             // GraphFusion.SequenceRowWrites
        FUSED_SEQUENCE_ROW_READS = 75,              // GraphFusion.SequenceRowReads
        // A delta-net layer's whole mixer in a step of few rows a sequence, served on ggml_metal inside the graph
        // (try_serve_gdn_step_metal, tsg_metal_gdn_step.h); declined, it runs its ops.
        FUSED_DELTA_NET_STEP = 76,                  // GraphFusion.DeltaNetStep
        // A DFlash2 drafter's convolutions and its walk through the candidates, one node each on ggml_metal (try_lower_draft).
        FUSED_DFLASH_CONV = 17,                     // GraphFusion.DFlashConv
        FUSED_DFLASH_SELECTOR_WALK = 77,            // GraphFusion.DFlashSelectorWalk
        // The attention of a step of few rows a sequence, from its projections to the gated output, served on ggml_metal inside the
        // graph (try_serve_step_attention_metal, tsg_metal_step_attn.h); declined, it runs its ops.
        FUSED_STEP_ATTENTION = 78,                  // GraphFusion.StepAttention
        FUSED_RING_STEP_ATTENTION = 79,             // GraphFusion.RingStepAttention
        FUSED_RING_KEYS = 80,                       // GraphFusion.RingKeys
        FUSED_SELECTED_STEP_ATTENTION = 81,         // GraphFusion.SelectedStepAttention
        // The n-gram layer of a prompt's rows behind its products, one node on ggml_metal (try_lower_ngram).
        FUSED_NGRAM_LAYER = 82,                     // GraphFusion.NgramLayer
        // A gated delta-product layer's whole mixer and the commit of its verify windows, one node each on ggml_metal and ggml_cuda
        // (try_serve_delta_product, tsg_delta_product.h); declined, they run their ops.
        FUSED_DELTA_PRODUCT = 83,                   // GraphFusion.DeltaProduct
        FUSED_DELTA_PRODUCT_COMMIT = 84,            // GraphFusion.DeltaProductCommit
        // A read and a write of a residual of three streams with constant weights: on ggml_metal and ggml_cuda a write and the reads
        // behind it are one node (try_lower_wide, tsg_wide_residual.h).
        FUSED_WIDE_READ = 85,                       // GraphFusion.WideRead
        FUSED_WIDE_WRITE = 86,                      // GraphFusion.WideWrite
        // The cells that an index picks for a sparse attention's rows: on ggml_metal a node (try_lower_index_picks, tsg_metal_prompt_picks.h).
        FUSED_INDEX_PICKS = 87,                     // GraphFusion.IndexPicks
        FUSED_Q6_SCREENED_GREEDY = 70,            // GraphFusion.Q6ScreenedGreedy
    };

    // A served region: the nodes built when it opened, which are its results.
    struct ServedRegion
    {
        int kind = 0;
        std::vector<ggml_tensor*> results;
        bool placed = false;   // a node of it is an effect of the graph: the one that stores the states, if any does
        bool writes = false;   // the program stores a state in it (a Cpy, a SetRows, an alias), which its nodes then do (visit_state_writers)
    };

    // A segment table a served DiT region reads on the host (the fused kernels take the segments by value): the I32 [3, n]
    // leaf's values as TSGH3DitSegment rows {start, end, column, 0}, at a stable address the nodes' parameters point at,
    // refilled from the leaf's input every run (a weight leaf's at build) and checked against the region's sequence.
    struct HostSegments
    {
        const ggml_tensor* leaf = nullptr;
        std::int64_t rows = 0, columns = 0;
        std::int64_t max_offset = 0;
        std::vector<std::int32_t> segs;   // 4 a segment; sized once, never reallocated
        bool filled = false;
    };

    struct TsgGraph
    {
        ggml_context* ctx = nullptr;
        ggml_cgraph* graph = nullptr;
        ggml_gallocr_t galloc = nullptr;
        int rank = 0;
        int max_nodes = 0;
        bool built = false;
        bool replayable = false;   // owns its allocator (else it may run once)
        bool reorder = false;      // let the backend reorder for concurrency (Metal), opted in per family
        bool backend_fusions = false;   // ggml-cuda's fusion allocation dependencies (GraphProgram.BackendFusions)
        std::int64_t widest_product_rows = 0;  // the widest weight-leaf or expert product's rows as built (row_invariant_decode)
        bool drafting = false;   // a drafter's step (IGraphExecutor.Drafting): its rows need not be row-invariant (TSGgml_GraphDrafting)
        bool row_steps = false;  // a decoder's decode step or verify window (GraphProgram.RowSteps, TSGgml_GraphRowSteps)
        bool ranked = false;     // one rank's graph of a ranked run (TSGgml_GraphRanked), which executes no DiT offload nodes
        bool ranked_checked = false;   // a ranked run has looked at the built graph and executes every node of it
        std::deque<tsg_rowinv_attention::rows> rowinv_attentions;   // row-invariant attentions' nodes (OP_FLASH_ATTN_EXT)
        int runs = 0;
        std::vector<ggml_tensor*> nodes;
        std::vector<Leaf> leaves;
        std::unordered_map<const ggml_tensor*, std::size_t> leaf_at;   // each leaf's place among them (leaf_of)
        std::vector<CausalMask> causal_masks;   // per-run input patterns, filled only for allocated leaves
        std::vector<Output> outputs;
        std::vector<GreedyHead> greedy;
        // Discrete GPUs: the inputs every run uploads, in one device buffer of the graph's own (pack_run_inputs), and the
        // pinned host block a run fills and sends in one copy; by tensor, each input's offset in both.
        std::unordered_map<const ggml_tensor*, std::size_t> packed;
        ggml_tensor* packed_span = nullptr;   // I8 over the whole device buffer
        std::uint8_t* packed_stage = nullptr;
        std::vector<std::uint8_t> packed_stage_pageable;   // where the device has no pinned host buffers
        std::uint8_t* result_stage = nullptr;   // small CUDA replay results, owned by ephemeral
        std::vector<ggml_tensor*> effects;
        std::vector<BufferHandle> ephemeral;
        // The backend optimizer's scheduler scratch that did not fit ctx (ggml_ops_graph_optimize.h): as long as the graph.
        tsg_graph_optimize_storage optimizer_storage;
        int allocation_nodes = 0;   // nodes the graph had for the allocator alone, taken out once it was allocated
        struct Alias { ggml_tensor* node; ggml_tensor* base; std::size_t offset; ggml_tensor* fallback; bool resident = false; };
        std::vector<Alias> aliases;   // (resident: the node's result lies inside its base)
        std::vector<ggml_tensor*> state_views;   // the built graph's views of its states and of the results inside them (rebind_states)
        bool state_views_listed = false;
        // Host-expert pauses (OP_MOE_HOST, tsg::HostMoeSegment) and the node each segment ends after.
        std::vector<tsg::HostMoeSegment> host_moe;
        // Per pause, nodes expanded after its route weights and before its ids: views that keep a fused router
        // chain's input and ids allocated (see build_host_experts). Null where not needed.
        std::vector<std::pair<ggml_tensor*, ggml_tensor*>> host_moe_holds;
        // The rows every host-expert pause of a shape reads (moe_in) and writes (moe_out), by (hidden, rows): one pair a
        // graph, bound in a buffer of its own (ephemeral) outside the allocator. Pauses run in order and each pause's
        // pair is read before the next one writes it, so the layers share it; pinned as graph outputs per pause, the
        // allocator kept every layer's pair to the end (3.3 GB for Qwen3.8-Flash-Next's 3.6K-token prompt).
        std::map<std::pair<std::int64_t, std::int64_t>, std::pair<ggml_tensor*, ggml_tensor*>> seam_rows;
        std::vector<int> seg_end;
        // Tensor-parallel partials (OP_ALLREDUCE) in program order: each ends a segment of TSGgml_GraphRunRanked, after
        // which the ranks sum it in place. A graph run alone (one rank) reads them as they are.
        std::vector<ggml_tensor*> tp_partials;
        std::vector<tsg::TpExchangeLayout> tp_layouts;   // one a partial (GraphOp.AllReduce's layout parameters)
        // Effects and pauses in program order (kind 0: effects[i], 1: host_moe[i]): the graph is expanded in this
        // order, so a pause's boundary tensors precede everything that reads its result.
        std::vector<std::pair<int, int>> order;
        // The served fused regions (TSGgml_GraphFusedBegin), the open regions (the served one's index, -1 for one whose ops are
        // built), the served region being recorded (-1: none) and the nodes its ops would have produced (no tensor: nothing
        // outside the region reads them).
        std::vector<ServedRegion> regions;
        std::vector<int> open_regions;
        int serving = -1;
        std::vector<char> skipped;
        // The program's products have thousands of rows (GraphProgram.WideTokenProducts): on ggml_cuda its run takes the DiT
        // offload's wide routes and it may serve the DiT regions in the graph. Set before the first node.
        bool wide_token_products = false;
        // The routes the program's family measured for its wide products and attentions (the GGML backend's lowering of
        // the program's GraphProgram.WideTokenProfile, GgmlWideTokenLowering); min_rows 0: MiniMax-H3's.
        tsg::DitWideRoutes wide_routes;
        // The FP4 types (TSG_Q8_ACTIVATIONS_* bits) whose products quantize their activations to 8 bits
        // (GraphProgram.Q8Nvfp4Activations, GraphProgram.Q8Mxfp4Activations): build() requests GGML_PREC_Q8 for src1 of every
        // MUL_MAT and MUL_MAT_ID on a matrix of those types. Set before the first node.
        int q8_fp4_activations = 0;
        // The program's products of INT4 weights in groups of 256 round each token's activations to int8, a scale a group
        // (GraphProgram.TokenInt8Activations), where this backend has kernels for it (int4_product): the weights' packed copies
        // those nodes read. Set before the first node.
        bool token_int8_activations = false;
        std::vector<std::shared_ptr<const tsg::Int4Groups>> int4_weights;
        // ggml_cuda: the codes node of each token tensor those products read, and the gated products' operands.
        std::unordered_map<const ggml_tensor*, ggml_tensor*> int8_tokens;
        // The program's dense products of many rows may round them to INT8, a scale for 32 inputs (GraphProgram.PromptInt8Activations): on ggml_metal
        // they are nodes (int8_product), which share a tensor's rounded rows. Set before the first node.
        bool prompt_int8 = false;
        std::unordered_map<const ggml_tensor*, ggml_tensor*> int8_rows, int8_planes;   // by the rows, by the matrix
        // A few-row product's bounded squares (ggml's rows of them, by which they are found) from that product's own kernel (few_rows_squared).
        std::unordered_map<const ggml_tensor*, ggml_tensor*> squared_rows;
        // F32 rows as TSG_GRAPH_HALF_ROWS nodes, by the rows: one for every product that takes them (dense_rows).
        std::unordered_map<const ggml_tensor*, ggml_tensor*> half_rows;
        // The F32 rows of such a product with an F32 matrix, by the product: a router's node multiplies them as they are (try_lower_picks).
        std::unordered_map<const ggml_tensor*, ggml_tensor*> float_rows;
        // The best so many of an index's scores as TSG_GRAPH_PROMPT_PICKS nodes, by the scores: one for every layer that shares them.
        std::map<std::pair<const ggml_tensor*, std::int64_t>, ggml_tensor*> prompt_picks;
        // Row-invariant steps: the whole product of a packed BF16 matrix, by the matrix and the rows, which its blocks share (weight_product).
        std::map<std::pair<const ggml_tensor*, const ggml_tensor*>, ggml_tensor*> packed_products;
        std::deque<tsg::Int4Pair> int4_pairs;
        int dit_regions = 0;                                     // regions served as DiT offload nodes
        // The rotated INT8 form of --diffusion-products int8 (tsg_int8_rot.h, int8rot_product): the weights' rotated rows
        // this graph's products read (kept alive while it lives), and the codes node of each token tensor they read, by
        // (tensor, 1 for its SwiGLU, rotation block).
        std::vector<std::shared_ptr<const tsg::Int8Rot>> int8rot_weights;
        std::map<std::tuple<const ggml_tensor*, int, int>, ggml_tensor*> int8rot_tokens;
        // CONV_2D nodes the platform's convolution library executes (MPSGraph on Metal, cuDNN on CUDA) between ggml views of
        // the rest of the graph (tsg::graph_compute_fast_conv): GraphOp.Conv2d where tsg::fast_conv_enabled.
        int fast_convs = 0;
        // TensorSharp's own graph ops (GraphOp.QuantRound, GraphOp.PoolMax1d) as GGML_OP_CUSTOM nodes and their descriptors
        // (the nodes' userdata: their addresses must not move). The CPU backend runs them itself, ggml_cuda on the fused-op
        // backend, ggml_metal on TensorSharp's Metal kernels between the graph's stretches and ggml_vulkan on the host
        // (owned_node, run_owned_offload).
        std::deque<tsg_dsv4_fused_desc> owned_descs;
        int owned_nodes = 0;
        std::int64_t few_experts_rows = 0;   // the most rows of a TSG_METAL_FEW_EXPERTS node of it
        // Nodes that take a causal mask by its pattern, with the mask they read otherwise: TSGgml_GraphCausalMasks gives their
        // descriptors its start, its floor and its block size at each run (i0, i1, i2; i2 0: by its values).
        std::vector<std::pair<ggml_tensor*, tsg_dsv4_fused_desc*>> causal_readers;
        // The objects of try_serve_delta_product's nodes, their sequences or layers, and of try_lower_wide's.
        std::deque<tsg_delta_product> delta_products;
        std::deque<tsg_wide_residual> wide_residuals;
        // The program's products of a few rows with quantized matrices may run together (GraphProgram.GroupedRowProducts): on ggml_cuda those of one input
        // are a node (group_row_products). Set before the first node.
        bool grouped_row_products = false;
        std::deque<tsg_grouped_products> grouped_products;
#if defined(TSG_GGML_USE_METAL)
        // The sequences or layers of try_serve_gdn_step_metal's nodes: the owned nodes' objects.
        std::deque<tsg_metal_gdn_step> metal_gdn_steps;
        // The batched decode attentions' and K/V stores' sequences (try_serve_decode_attention_metal).
        std::deque<tsg_decode_attn_batch> metal_attn_batches;
        std::deque<tsg_decode_kv_batch> metal_kv_batches;
        std::deque<tsg_decode_row_batch> metal_row_batches;
        // The sequences of try_serve_step_attention_metal's and try_serve_index_keys_metal's nodes.
        std::deque<tsg_metal_step_attn> metal_step_attns;
        std::deque<tsg_metal_step_index> metal_step_indexes;
        std::deque<tsg::MetalStepNgram> metal_ngram_layers;   // of try_lower_ngram's nodes
#endif
#if defined(TSG_GGML_USE_CUDA)
        // Inkling 2's fused nodes (try_serve_inkling) and their descriptors (the nodes' userdata, so their addresses must
        // not move): a graph holding any runs on the TensorSharp fused-op backend that wraps ggml-cuda.
        std::deque<tsg_dsv4_fused_desc> inkling_descs;
        std::deque<tsg_inkling_conv_batch> inkling_conv_batches;
        std::deque<tsg_gdn_batch> gdn_batches;   // the batched delta-net nodes' sequences (try_serve_gdn_decode)
        std::deque<tsg_gdn_batch> prefill_row_joins; // computed operands, expanded in graph order through their dependency edges
        std::deque<tsg_gdn_prefill_batch> gdn_prefill_batches;
        std::unordered_map<ggml_tensor*, ggml_tensor*> hc_prepared_streams;   // residual view -> fused scatter buffer
        struct HcPrefillNorm { ggml_tensor* gamma; ggml_tensor* normalized; float eps; };
        std::unordered_map<ggml_tensor*, HcPrefillNorm> hc_prefill_norms;
        struct HcUpGemv { ggml_tensor* mixed; ggml_tensor* norm; ggml_tensor* weights; ggml_tensor* lo; };
        std::vector<HcUpGemv> hc_up_gemvs;
        std::deque<tsg_decode_attention_batch> decode_attention_batches;
        std::deque<tsg_qsa_key_batch> qsa_key_batches;
        struct
        {
            int depth = -1;
            int window = 0, picks = 0;
            bool indexed_decode = false;
            ggml_tensor* q = nullptr;
            ggml_tensor* k = nullptr;
            ggml_tensor* v = nullptr;
            ggml_tensor* positions = nullptr;
            bool direct_index = false;
        } qsa_selected;
        std::deque<tsg_kv_store_batch> kv_store_batches;
        int inkling_nodes = 0;
        bool uses_cuda_byte_lookup = false;
        bool prefer_whole_cuda_replay = false;
        std::vector<std::shared_ptr<tsg_ple_uva_table>> ple_uva_tables;
        void* inkling_capture = nullptr;   // the whole run as one CUDA graph (tsg_inkling_compute)
        // TensorSharp's exact F32 products (weight_product's lowering of an F32 operand request, and the tiled F32 SGEMM of an
        // exact attention over more than TSG_PRECISION_DECODE_COLUMNS queries): their cuBLAS scratch grows on demand, which a
        // CUDA stream capture cannot do, so such a graph is never captured.
        bool exact_products = false;
        TsgSharedExpertOverlap* shared_expert_overlap = nullptr;
        std::unordered_map<ggml_tensor*, void*> shared_expert_forks;
#endif
        // The last run returned with its work queued (it handed the host nothing: its rows went on as kept outputs), or a hand-off
        // copy out of a kept output of this replaying graph is queued: the next run of this graph waits for that work
        // (upload_fence) before it rewrites its staged block or any other input.
        bool async_pending = false;
        void* upload_fence = nullptr;
        // The next run's inputs whose values are still being read (TSGgml_GraphLateInputs: the tensor, its
        // TSGgml_HostTableRowsBegin handle), and the first graph node that reads each one asked for so far.
        std::vector<std::pair<ggml_tensor*, void*>> late;
        std::unordered_map<const ggml_tensor*, int> late_node;
        // A modulation or gated residual of this graph ran its ops because its segment table is not one the fused kernels
        // take (more than tsg_h3_fused_max_segments(), or not on the host): MiniMax-H3's native DiT then builds the whole
        // block unfused, its BF16 SwiGLU-in-GEMM included, so a BF16 SwigluFfn is not served either.
        bool modulations_unserved = false;
        // The key-padding masks of the graph's lowered DiT attentions (h3_attend on ggml-metal), one per sequence length.
        tsg::H3FlashMasks flash_masks;
        std::vector<std::unique_ptr<HostSegments>> host_segments;
        // Bonsai2 PRISM: the rotated activation each (input, transform) products share (see weight_product).
        tsg::BonsaiMemo bonsai;
        // ggml-cpu: the repacked weight copies this graph's leaves are bound to (kept alive while it lives), and the most
        // activation rows any weight product reads (which thread pool runs the graph).
        std::vector<tsg::CpuRepackedRef> repacked;
        std::int64_t product_rows = 0;

        ~TsgGraph()
        {
#if defined(TSG_GGML_USE_CUDA)
            if (inkling_capture != nullptr)
            {
                host_read_barrier();
                tsg_inkling_capture_free(inkling_capture);
            }
            if (shared_expert_overlap != nullptr)
            {
                host_read_barrier();
                tsg_shared_expert_overlap_free(shared_expert_overlap);
            }
            tsg_cuda_fence_free(upload_fence);
#endif
            if (galloc != nullptr)
            {
                host_read_barrier();
                ggml_gallocr_free(galloc);
            }
            ephemeral.clear();
            if (ctx != nullptr) ggml_free(ctx);
        }
    };

    ggml_backend_t graph_backend(const TsgGraph*) { return g_backend; }

    // What a ggml_cuda run leaves free for what ggml-cuda allocates while it runs: cudaGraphInstantiate for a step it captured
    // and its memory pool's growth, each of which aborts the process when the device is full (CUDA_CHECK). A run that would
    // start under it fails as a graph's compute allocation does, before anything ran, so the runtime frees its caches and
    // retries, then runs fewer rows (StandardDecoderModel.TryForwardSlots). Qwen4-35B-A3B UD-IQ4_XS on a 24 GB A5000 (20.2 GB
    // loaded): sixteen streams after a 16K-token prompt took the device to 0 bytes free (pooled slots re-uploading their
    // dropped device copies), and the next wave's decode graph aborted in cudaGraphInstantiate.
    constexpr std::int64_t kCudaRunFloor = std::int64_t(128) << 20;

    // The runs of a graph that are checked: ggml-cuda captures and instantiates a graph within its first two runs (a warm-up
    // run, then the capture); a replay allocates nothing. Checked at every run, the query (cudaMemGetInfo, 0.05-0.3 ms on an
    // A5000 under load) cost Qwen4-35B-A3B's MTP decode 143 -> 99 tok/s: its several graphs a token no longer overlapped.
    constexpr int kCudaCheckedRuns = 2;

    bool cuda_run_has_room()
    {
        if (g_backend_type != BACKEND_TYPE_CUDA) return true;
        std::int64_t free_b = 0, total_b = 0;
        if (!TSGgml_DeviceMemoryInfo(&free_b, &total_b) || total_b <= 0 || free_b >= kCudaRunFloor) return true;
        if (TSGgml_ReleaseKeptArenas() > 0 && TSGgml_DeviceMemoryInfo(&free_b, &total_b) && free_b >= kCudaRunFloor)
            return true;
        char message[256];
        std::snprintf(message, sizeof(message),
                      "graph builder: failed to allocate the graph's compute memory (the CUDA device has %.1f MB free, under the "
                      "%lld MB a run keeps for ggml-cuda).", free_b / 1048576.0, static_cast<long long>(kCudaRunFloor >> 20));
        set_last_error(message);
        return false;
    }


    ggml_tensor* node_at(TsgGraph* g, int index)
    {
        if (index < 0) return nullptr;
        if (index >= static_cast<int>(g->nodes.size()))
            throw std::runtime_error("graph builder: source node index out of range");
        if (g->skipped[static_cast<std::size_t>(index)])
            throw std::runtime_error("graph builder: node " + std::to_string(index)
                                     + " is inside a region that one kernel computes; only the region's results are read after it");
        return g->nodes[static_cast<std::size_t>(index)];
    }

    int push(TsgGraph* g, ggml_tensor* t)
    {
        if (t == nullptr) throw std::runtime_error("graph builder: ggml returned no node");
        g->nodes.push_back(t);
        g->skipped.push_back(0);
        return static_cast<int>(g->nodes.size()) - 1;
    }

    // A node of a served region's ops: numbered like the program's, never built.
    int push_skipped(TsgGraph* g)
    {
        g->nodes.push_back(nullptr);
        g->skipped.push_back(1);
        return static_cast<int>(g->nodes.size()) - 1;
    }

    // (Every product of a program asks what its operand is: Qwen4-35B-A3B's decode graphs have a thousand leaves.)
    Leaf* leaf_of(TsgGraph* g, const ggml_tensor* t)
    {
        const auto at = g->leaf_at.find(t);
        return at == g->leaf_at.end() ? nullptr : &g->leaves[at->second];
    }

    /// src copied into dst (GraphOp.Cpy). On ggml-cuda a state's new contents go in through a flat view of it, one row of all its
    /// values: the form ggml-cuda's recurrent kernels look for to take the store in themselves (the gated delta net's and the
    /// Mamba-2 scan's state, the causal convolution's history: fusion.cu's cache fusions and ggml_cuda_try_fuse_ssm_conv_state).
    /// A store they do not take costs less too: a history's last columns are packed by one kernel, where equal shapes take a
    /// 2D copy of one element group a channel (98 KiB in 5.1 against 1.5 us, RTX PRO 4000 Blackwell).
    ggml_tensor* copy_into(TsgGraph* g, ggml_tensor* src, ggml_tensor* dst)
    {
        const ggml_tensor* root = dst->view_src != nullptr ? dst->view_src : dst;
        const Leaf* leaf = g_backend_type == BACKEND_TYPE_CUDA && dst->type == GGML_TYPE_F32 && src->type == GGML_TYPE_F32
                && (dst->ne[1] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1 || dst->op != GGML_OP_VIEW) && ggml_is_contiguous(dst)
            ? leaf_of(g, root) : nullptr;
        if (leaf == nullptr || leaf->role != LEAF_STATE) return ggml_cpy(g->ctx, src, dst);
        ggml_tensor* stored = ggml_cpy(g->ctx, src, ggml_view_1d(g->ctx, dst, ggml_nelements(dst), 0));
        // What reads the node reads dst's shape; an effect (the usual case) is the copy itself (TSGgml_GraphEffect).
        return ggml_reshape(g->ctx, stored, dst);
    }

    /// Row-invariant steps on ggml-cuda (TSGgml_SetRowInvariantDecode; TS_GGML_ROW_INVARIANT_DECODE=1 through GgmlContext):
    /// a step of 2 to kRowInvariantRows rows - a speculative verify window, a batched decode step of several sequences -
    /// computes every row as the one-row decode step at that row's position computes it, bit for bit, so greedy speculative
    /// decoding and batched greedy decoding answer as plain greedy decoding does. ggml-cuda picks its kernels by a step's rows
    /// and each rounds its own way (A40, ggml v1.4.0, GgmlCudaRowInvariantOpsTests):
    /// - a quantized product's columns: the one-column mat-vec (four warps), the same bits up to four columns, two warps from
    ///   five (apart where a row takes several loop trips), few-row MMQ from 3 to 6 columns over rows of 2,048 values or more,
    ///   MMQ from nine;
    /// - a float product's: the one-column mat-vec (BF16 rows of 256 values or more: a kernel of their own, gemv16), then other
    ///   mat-vec layouts, kernels for few values or few outputs (mm-small-k.cu, mm-small-m.cu), tensor-core MMF (TF32 for F32)
    ///   or cuBLAS;
    /// - a token's experts: the one-token mat-vec (four warps a route) alone, a warp a token beside other tokens, MMQ past eight;
    /// - an attention's query rows: its tiles and key splits follow the rows (ncols1, stream-k), apart from 3 to 5 rows on;
    /// - a norm's fusion with its weight and the residual add or rotation, taken by graph topology (build()), and the routed
    ///   experts' weighted sum, taken by the allocator's placements (expert_weighted_sum_head).
    /// The one-row step keeps its kernels and fusions but three: a float matrix's one-column fused product, the norm's
    /// fusion past its weight and the experts' weighted sum; nothing else it runs costs more (A40, synthetic
    /// Qwen3.5 of 16 Q4_K layers: 1.58 against 1.60 ms a step). A step of several rows computes each row with the one-row
    /// step's arithmetic: a quantized matrix's rows in ggml's own product up to its one-layout width (mat_vec_columns), past
    /// it in one pass with the one-column mat-vec's arithmetic (tsg_rowinv.h); a float matrix's rows on the broadcast axis, or
    /// one by one where ggml-cuda gives one column a kernel of its own (weight_product);
    /// each token's experts as one-token routes in one product (experts_product); each attention row as ggml's one-row flash
    /// attention over the keys its one-row step reads (tsg_rowinv.h: ggml-cuda splits a row's keys by the keys it is given,
    /// so a row over the window's wider keys had rounded apart, on an RTX 4090 from 512 keys, on an A40 from about 4K). That
    /// costs a verify window more past the one-layout width, where ggml takes tensor-core kernels: the same model's windows
    /// of 2 / 4 / 8 / 16 rows ran in 1.80 / 2.63 / 4.38 / 9.8 ms against 1.75 / 1.96 / 2.16 / 3.2. Only a decoder's decode
    /// steps and verify windows take this (TSGgml_GraphRowSteps, row_invariant): prompt chunks, diffusion and vision
    /// networks, speech heads and every other graph keep ggml's kernels and fusions with the switch on, and so do a
    /// drafter's steps (TSGgml_GraphDrafting): their proposals are verified.
    std::atomic<int> g_row_invariant_decode{0};

    bool row_invariant_decode() { return g_row_invariant_decode.load(std::memory_order_relaxed) != 0 && g_backend_type == BACKEND_TYPE_CUDA; }

    /// The most rows a row-invariant step computes as one-row steps (a verify window of a few sequences, a batched decode).
    constexpr std::int64_t kRowInvariantRows = 64;

    /// A graph the row-invariant steps apply to: a decoder's decode step or verify window (TSGgml_GraphRowSteps), not a
    /// drafter's (TSGgml_GraphDrafting). Prompt chunks, diffusion and vision networks, speech heads and every graph built
    /// for something else keep ggml's kernels and fusions with the switch on.
    bool row_invariant(const TsgGraph* g) { return row_invariant_decode() && g->row_steps && !g->drafting; }

    // GraphAttentionRows.PromptChunk (an attention's ip rows kind): one sequence's prompt chunk, whose rows a row-invariant
    // step need not compute as one-row steps (a plain and a speculating request prefill the same chunks).
    constexpr std::int64_t kPromptChunkRows = 1;

    /// Rows of a step the row-invariant products compute as one-row steps (one row is already its own step).
    bool decode_size(std::int64_t rows) { return rows >= 2 && rows <= kRowInvariantRows; }

    ggml_tensor* weight_product_as_ggml(TsgGraph* g, ggml_tensor* w, ggml_tensor* x, bool own);

    /// The most decode rows of quantized matrix <paramref name="w"/> ggml-cuda's mat-vec lays out as it does one column: four
    /// (mmvq-config-*.cuh at v1.4.0: 128 threads for one to four columns, 64 for five to eight), fewer for the types
    /// it gives to its few-row MMQ from three or four columns over rows of 2048 values or more (ggml_cuda_mmq_few_min_ncols
    /// on Ampere and newer: Q3_K and Q5_K from 3, Q4_K, Q6_K and IQ4_NL from 4; Q8_0 and IQ3_S from 5, IQ4_XS from 6),
    /// whose tensor-core tiles round a row unlike the mat-vec. Qwen3.8 Flash Next's row beside three other sequences parted
    /// first at its layer-0 Q4_K gate product this way (A40), where its IQ4_XS products, and every product beside one
    /// sequence, were bit for bit.
    std::int64_t mat_vec_columns(const ggml_tensor* w)
    {
        if (w->ne[0] >= 8 * 256)
            switch (w->type)
            {
            case GGML_TYPE_Q3_K: case GGML_TYPE_Q5_K: return 2;
            case GGML_TYPE_Q4_K: case GGML_TYPE_Q6_K: case GGML_TYPE_IQ4_NL: return 3;
            default: break;
            }
        return 4;
    }

    /// Whether a + b is the first ADD of a token's routed experts' weighted sum: both operands views of one MUL (the experts'
    /// results by their route weights) that reads an expert product (MUL_MAT_ID), directly, through views, or through another
    /// such MUL (a per-expert scale). ggml-cuda sums that chain - the MUL, the routes' views and their ADDs - in one kernel
    /// (moe_weighted_reduction at v1.4.0) whose multiply-adds round unlike the chain's products and sums, and takes it only
    /// where the allocator kept the chain's memory apart (ggml_cuda_check_fusion_memory_ranges): a synthetic Qwen3.5 MoE's
    /// one-row steps fused 3 of its 4 layers, its 2-row verify windows none and its 5-row windows all 4 (RTX 4090), and the
    /// windows' rows parted from the decode rows. (An output in the chain also stops the fusion, but keeps its memory: the
    /// MULs as outputs had held 40 MiB more for Qwen4-35B-A3B's 16-row windows, which then did not fit on a 24 GB GPU.)
    bool expert_weighted_sum_head(const ggml_tensor* a, const ggml_tensor* b)
    {
        if (a == nullptr || b == nullptr || a->op != GGML_OP_VIEW || b->op != GGML_OP_VIEW || a->view_src == nullptr
            || a->view_src != b->view_src || a->view_src->op != GGML_OP_MUL)
            return false;
        const auto reads_experts = [](const ggml_tensor* t, int depth, const auto& self) -> bool {
            while (t != nullptr && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE)) t = t->src[0];
            if (t == nullptr) return false;
            if (t->op == GGML_OP_MUL_MAT_ID) return true;
            return t->op == GGML_OP_MUL && depth < 2 && (self(t->src[0], depth + 1, self) || self(t->src[1], depth + 1, self));
        };
        const ggml_tensor* mul = a->view_src;
        return reads_experts(mul->src[0], 0, reads_experts) || reads_experts(mul->src[1], 0, reads_experts);
    }

    // GraphProductPrecision.ExactRows (C#): a float weight's product whose every column is reduced in one fixed order, whatever
    // the columns beside it (exact_rows_product).
    constexpr int kExactRowsProduct = 11;
    ggml_tensor* exact_rows_product(TsgGraph* g, ggml_tensor* w, ggml_tensor* x);
    ggml_tensor* int4_product(TsgGraph* g, ggml_tensor* w, ggml_tensor* x);
    ggml_tensor* int8rot_product(TsgGraph* g, ggml_tensor* w, ggml_tensor* x);

    /// w · x. A weight leaf (or a row block of one) whose host bytes carry a Bonsai2 PRISM transform
    /// (TSGgml_BonsaiRegisterWeight, keyed by those bytes) reads x rotated, as Qwen35Model's graphs do
    /// (tsg::bonsai_mul_mat); every product of one input under one transform shares the rotation. A decode-size product of
    /// a float matrix on ggml-cuda runs each row as a one-column product (row_invariant_decode). <paramref name="prec"/>:
    /// the accumulation precision the op asked for (0: ggml's default), set on the product itself; <paramref name="srcPrec"/>:
    /// the smallest precision x may be converted to inside it (ggml_prec_set_src on src[1]; 0: ggml's default). On ggml_cuda,
    /// whose supports_op refuses an F32 operand request (Ampere and newer), an F32 request runs as TensorSharp's exact F32
    /// product on the fused-op backend (tsg_matmul_require_f32: cuBLAS at full F32, the legacy DeepSeek V4.1 engines'
    /// precise_matmul). ExactRows (prec = kExactRowsProduct) takes exact_rows_product.
#if defined(TSG_GGML_USE_CUDA)
    ggml_backend_t inkling_backend();
    ggml_tensor* inkling_node(TsgGraph* g, int kind, ggml_type type, std::int64_t ne0, std::int64_t ne1, std::int64_t ne2, std::int64_t ne3,
                              std::initializer_list<ggml_tensor*> args, int i0 = 0, int i1 = 0, int i2 = 0, int i3 = 0, float f0 = 0.0f,
                              float f1 = 0.0f);
#endif
    // GraphOp.Gelu with Exact on ggml-cpu: 0.5 x (1 + tanh(sqrt(2 / pi) x (1 + 0.044715 x^2))) in F32 over the rows' disjoint
    // spans (upstream's CPU GELU rounds through a half table). Saturates where tanh does: 0 below -10, x above 10.
    static void exact_gelu_f32(ggml_tensor* dst, const ggml_tensor* a, int ith, int nth, void*)
    {
        const auto* x = static_cast<const float*>(a->data);
        auto* y = static_cast<float*>(dst->data);
        const std::int64_t count = ggml_nelements(dst);
        const std::int64_t begin = count * ith / nth, end = count * (ith + 1) / nth;
        for (std::int64_t i = begin; i < end; ++i)
        {
            const float v = x[i];
            y[i] = v <= -10.0f ? 0.0f : v >= 10.0f ? v
                : 0.5f * v * (1.0f + std::tanh(0.7978845608028654f * v * (1.0f + 0.044715f * v * v)));
        }
    }

    // GraphOp.Snake on ggml-cpu: x + b sin(a x)^2 over the rows' disjoint spans, a and b repeated over x (upstream's CPU sine is
    // one libm call a value). sin^2 has period pi, so the reduction to [-pi/2, pi/2] needs no sign, and the loop vectorizes;
    // the polynomial's sin^2 is within 3e-7 of the function for |a x| up to 1000, past which libm's takes over.
    static void snake_f32(ggml_tensor* dst, const ggml_tensor* x, const ggml_tensor* a, const ggml_tensor* b, int ith, int nth, void*)
    {
        const std::int64_t cols = x->ne[0], rows = ggml_nrows(x);
        // Rows of samples are few and long, rows of channels many and short: the threads share out values either way.
        const std::int64_t count = cols * rows, begin = count * ith / nth, end = count * (ith + 1) / nth;
        auto row_of = [](const ggml_tensor* t, std::int64_t i1, std::int64_t i2, std::int64_t i3) {
            return reinterpret_cast<const float*>(static_cast<const char*>(t->data) + (i1 % t->ne[1]) * t->nb[1] + (i2 % t->ne[2]) * t->nb[2]
                                                  + (i3 % t->ne[3]) * t->nb[3]);
        };
        constexpr std::int64_t span = 256;
        float av[span], bv[span], s2[span];
        for (std::int64_t at = begin; at < end;)
        {
            const std::int64_t row = at / cols, col = at % cols;
            const std::int64_t n = std::min({ span, cols - col, end - at });
            const std::int64_t i1 = row % x->ne[1], i2 = (row / x->ne[1]) % x->ne[2], i3 = row / (x->ne[1] * x->ne[2]);
            const float* xs = row_of(x, i1, i2, i3) + col;
            const float* as = row_of(a, i1, i2, i3);
            const float* bs = row_of(b, i1, i2, i3);
            float* ys = static_cast<float*>(dst->data) + at;
            float widest = 0.0f;
            for (std::int64_t i = 0; i < n; ++i)
            {
                av[i] = (a->ne[0] == 1 ? as[0] : as[col + i]) * xs[i];
                bv[i] = b->ne[0] == 1 ? bs[0] : bs[col + i];
                widest = std::max(widest, std::fabs(av[i]));
            }
            if (widest <= 1000.0f)
            {
                for (std::int64_t i = 0; i < n; ++i)
                {
                    const float turns = std::nearbyint(av[i] * 0.31830987334251404f);
                    const float r = ((av[i] - turns * 3.140625f) - turns * 0.0009675025939941406f) - turns * 1.5099580252808664e-07f;
                    const float r2 = r * r;
                    const float u = ((2.6348145638621645e-06f * r2 - 0.00019822761532850564f) * r2 + 0.008333242498338223f) * r2 - 0.1666666567325592f;
                    const float s = r + r * r2 * u;
                    s2[i] = s * s;
                }
            }
            else
            {
                for (std::int64_t i = 0; i < n; ++i)
                {
                    const float s = std::sin(av[i]);
                    s2[i] = s * s;
                }
            }
            for (std::int64_t i = 0; i < n; ++i) ys[i] = xs[i] + s2[i] * bv[i];
            at += n;
        }
    }

    // Whether this graph's run executes the DiT offload's nodes (tsg::h3_fused_node and the rotated INT8 kinds: GGML_OP_CUSTOM
    // nodes that only tsg::dit_offload_compute knows) and applies the offload's wide routes. A graph run alone does
    // (TSGgml_GraphRun). A ranked run (TSGgml_GraphRunRanked) hands each rank's graph to ggml's own backend, or to the fused-op
    // backend, and ggml-cuda ends the process on the first such node ("op not supported ... (CUSTOM)"). So everything that
    // makes one, or that leaves a product to those routes, asks here first: a rank's graph keeps ggml's own operations.
    bool takes_dit_nodes(const TsgGraph* g) { return !g->ranked; }

    // A wide program's product of a block-quantized weight over the SwiGLU of [gate | value] rows (an MLP's down projection
    // reading its up projection through ggml_swiglu), where the run takes the product on cuBLAS BF16: one fused node whose
    // GEMM reads the SwiGLU as it narrows its input to BF16 (tsg_cuda_quant_gemm with x_swiglu, narrow_swiglu_bf16). The GLU
    // node and its F32 [width, rows] result then leave the graph when this product was their only reader. The values are
    // those of GLU then the product bit for bit: ggml-cuda's SwiGLU arithmetic in F32 (x / (1 + expf(-x)) * up, the same
    // fast-math build), rounded to BF16 once, as the product's own narrowing rounds the GLU's result. Null where the pattern
    // or the route does not apply (int8 products keep their own SwiGLU form, the SwigluFfn region's).
    ggml_tensor* wide_swiglu_product(TsgGraph* g, ggml_tensor* w, ggml_tensor* x)
    {
#if defined(TSG_GGML_USE_CUDA)
        if (!g->wide_token_products || !takes_dit_nodes(g) || g_backend_type != BACKEND_TYPE_CUDA) return nullptr;
        if (x == nullptr || x->op != GGML_OP_GLU || x->src[0] == nullptr || x->src[1] != nullptr) return nullptr;
        std::int32_t glu[2] = { 0, 0 };   // ggml_glu_impl: the op, then whether the halves are swapped
        std::memcpy(glu, x->op_params, sizeof(glu));
        if (glu[0] != static_cast<std::int32_t>(GGML_GLU_OP_SWIGLU) || glu[1] != 0) return nullptr;
        ggml_tensor* gv = x->src[0];
        if (!tsg::h3_wide_swiglu_takes(w, gv, g->wide_routes.min_rows > 0 ? &g->wide_routes : nullptr)) return nullptr;
        tsg::H3FusedParams narrow{};
        narrow.kind = tsg::H3_FUSED_F16_GEMM;
        narrow.f0 = 1.0f;   // the GEMM reads SwiGLU(gv) as it narrows its input
        return tsg::h3_fused_node(g->ctx, w->ne[1], gv->ne[1], { w, gv, nullptr }, narrow);
#else
        (void) g; (void) w; (void) x;
        return nullptr;
#endif
    }

    ggml_tensor* weight_product(TsgGraph* g, ggml_tensor* w, ggml_tensor* x, int prec = 0, int srcPrec = 0)
    {
        if (prec == kExactRowsProduct) return exact_rows_product(g, w, x);
        if (g->token_int8_activations && prec == 0 && srcPrec == 0)
            if (ggml_tensor* r = int4_product(g, w, x)) return r;
        // --diffusion-products int8: a wide program's product from the weight's rotated INT8 rows (tsg_int8_rot.h). A
        // weight that is published rotated rows (an I8 leaf) has no other product.
        if ((g->wide_token_products && prec == 0 && srcPrec == 0) || w->type == GGML_TYPE_I8)
        {
            if (ggml_tensor* r = int8rot_product(g, w, x)) return r;
            if (w->type == GGML_TYPE_I8)
                throw std::runtime_error("graph builder: an INT8 weight's product runs only as rotated INT8 rows (a registered "
                                         "ConvRot weight [K, N] of whole 64-value tiles over F32 rows, on ggml_cuda or the CPU backend)");
        }
#if defined(TSG_GGML_USE_CUDA)
        // F16 operands with F32 accumulation (acc GGML_PREC_F32, src GGML_PREC_F16) of an F16 weight on ggml_cuda:
        // TensorSharp's tensor-core linear (tsg_linear_f16: one cuBLASLt GEMM, F16 operands, F32 accumulation), which the
        // per-op Qwen-VL tower ran. ggml-cuda honours an F32 accumulation request on an F16 weight only by widening the
        // weight to F32 (SGEMM), and without it accumulates in F16 (CUBLAS_COMPUTE_16F).
        if (srcPrec == GGML_PREC_F16 && prec == GGML_PREC_F32 && g_backend_type == BACKEND_TYPE_CUDA && w->type == GGML_TYPE_F16
            && ggml_is_contiguous(w) && w->ne[2] == 1 && w->ne[3] == 1 && x->ne[2] == 1 && x->ne[3] == 1
            && ((x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float)) || (x->type == GGML_TYPE_F16 && ggml_is_contiguous(x)))
            && inkling_backend() != nullptr)
        {
            g->owned_nodes++;   // the graph runs on the fused-op backend, which launches the GEMM
            return tsg_linear_f16(g->ctx, w, x, nullptr, nullptr, false);
        }
#endif
        if (srcPrec != 0)
        {
            // The product exactly as ggml runs it, with both precisions on it (a TensorSharp product, a mat-vec split or a
            // CPU weight product would not carry the request).
            ggml_tensor* r = tsg_mul_mat(g->ctx, w, x);
            if (prec != 0) ggml_prec_set_acc(r, static_cast<ggml_prec>(prec));
#if defined(TSG_GGML_USE_CUDA)
            if (g_backend_type == BACKEND_TYPE_CUDA && srcPrec == GGML_PREC_F32)
            {
                if (inkling_backend() != nullptr)
                {
                    tsg_matmul_require_f32(g->ctx, r);
                    g->owned_nodes++;   // the graph runs on the fused-op backend, which launches the exact product
                    g->exact_products = true;
                    return r;
                }
                static std::atomic<bool> said{false};
                if (!said.exchange(true))
                    std::fprintf(stderr, "[graph builder] an F32-operand product on ggml_cuda found no fused-op backend for "
                                         "TensorSharp's exact F32 product: it runs as ggml's (F32 accumulation, TF32 operands)\n");
                return r;
            }
#endif
            ggml_prec_set_src(r, static_cast<ggml_prec>(srcPrec), 1);
            return r;
        }
        // The step's rows, as its weight products read them (a product of two activations, as Qwen4Exp's hyper-connection
        // outer product of [1, n, rows] by [1, hc, rows], reads hc columns a row): row-invariant steps keep ggml-cuda's fusions
        // that round apart from their unfused chains off at decode size (build()).
        {
            const ggml_tensor* base = w;
            while (base->view_src != nullptr) base = base->view_src;
            if (Leaf* leaf = leaf_of(g, base); leaf != nullptr && leaf->role == LEAF_WEIGHT)
                g->widest_product_rows = std::max(g->widest_product_rows, x->ne[1] * x->ne[2] * x->ne[3]);
        }
        if (prec == 0)
            if (ggml_tensor* r = wide_swiglu_product(g, w, x)) return r;
        // Row-invariant steps: a block of a larger BF16 matrix comes out of the whole matrix's product. Since ggml 1.4 the warps that sum a row
        // of a BF16 matrix against one column depend on how many rows the matrix has (gemv16 in mm-small-m.cu: the fewer, the more warps), so
        // the same row may round apart in a block and in the whole. A one-row step multiplies by a packed matrix where a window takes its
        // blocks (the in-projection of Qwen 3.5's delta net): every step then multiplies by the whole, once for the blocks that read the same rows.
        if (prec == 0 && w->type == GGML_TYPE_BF16 && w->view_src != nullptr && row_invariant(g) && x->ne[1] <= kRowInvariantRows && x->ne[2] == 1
            && x->ne[3] == 1 && w->ne[2] == 1 && w->ne[3] == 1)
        {
            ggml_tensor* whole = w->view_src;
            const Leaf* leaf = leaf_of(g, whole);
            if (leaf != nullptr && leaf->role == LEAF_WEIGHT && whole->ne[0] == w->ne[0] && whole->nb[1] == w->nb[1] && whole->ne[1] > w->ne[1]
                && whole->ne[2] == 1 && whole->ne[3] == 1 && w->view_offs % w->nb[1] == 0)
            {
                ggml_tensor*& product = g->packed_products[{ whole, x }];
                if (product == nullptr) product = weight_product(g, whole, x);
                ggml_tensor* rows = ggml_view_2d(g->ctx, product, w->ne[1], x->ne[1], product->nb[1], w->view_offs / w->nb[1] * sizeof(float));
                return x->ne[1] == 1 ? rows : ggml_cont(g->ctx, rows);
            }
        }
        // Row-invariant steps (row_invariant): each row of a float matrix's product a one-column product on the broadcast
        // axis, a quantized matrix's rows in one pass with ggml-cuda's one-column arithmetic (tsg_rowinv.h), else in
        // products of its one-layout width (mat_vec_columns).
        if (row_invariant(g) && decode_size(x->ne[1]) && x->ne[2] == 1 && x->ne[3] == 1 && w->ne[2] == 1 && w->ne[3] == 1
            && (w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16) && !tsg::bonsai_any_transform())
        {
            ggml_tensor* xc = ggml_is_contiguous(x) ? x : ggml_cont(g->ctx, x);
            // Up to 16 outputs of rows of up to 8 values (a hyper-connection's mix of its streams): since ggml 1.4 a thread of its
            // own sums each column, one value after the other (mm-small-k.cu), whatever the columns beside it: the rows as they
            // are. On the broadcast axis they would take the mat-vec, which sums pairs, and the one-row step the other kernel.
            if (x->type == GGML_TYPE_F32 && w->ne[0] <= 8 && w->ne[1] <= 16 && w->nb[0] == ggml_type_size(w->type))
            {
                ggml_tensor* r = tsg_mul_mat(g->ctx, w, xc);
                if (prec != 0) ggml_prec_set_acc(r, static_cast<ggml_prec>(prec));
                return r;
            }
            // BF16 weights have kernels of their own for one column on ggml-cuda: a warp a row for rows of 65 to 512 values
            // (launch_mul_mat_vec_f), its reduction a warp's, and since ggml 1.4 from 256 values one that loads 16 bytes of
            // weights a lane (gemv16, mm-small-m.cu). The product of several channels takes the mat-vec with its block reduction:
            // each row its own one-column product (the QSA indexer's projections of a 256-wide model had rounded apart and parted
            // a near tie of its selection).
            if (w->type == GGML_TYPE_BF16 && x->type == GGML_TYPE_F32 && w->ne[0] > 64)
            {
                ggml_tensor* out = nullptr;
                for (std::int64_t c = 0; c < x->ne[1]; ++c)
                {
                    ggml_tensor* part = tsg_mul_mat(g->ctx, w, ggml_view_2d(g->ctx, xc, x->ne[0], 1, xc->nb[1], static_cast<std::size_t>(c) * xc->nb[1]));
                    if (prec != 0) ggml_prec_set_acc(part, static_cast<ggml_prec>(prec));
                    out = out == nullptr ? part : ggml_concat(g->ctx, out, part, 1);
                }
                return out;
            }
            ggml_tensor* r = tsg_mul_mat(g->ctx, w, ggml_reshape_3d(g->ctx, xc, x->ne[0], 1, x->ne[1]));
            if (prec != 0) ggml_prec_set_acc(r, static_cast<ggml_prec>(prec));
            return ggml_reshape_2d(g->ctx, r, r->ne[0], x->ne[1]);
        }
#if defined(TSG_GGML_USE_CUDA)
        // A quantized matrix's rows of a row-invariant step in one pass over the matrix, each column as ggml-cuda's
        // one-column mat-vec computes it (tsg_rowinv.h).
        if (row_invariant(g) && decode_size(x->ne[1]) && x->ne[2] == 1 && x->ne[3] == 1 && w->ne[2] == 1 && w->ne[3] == 1
            && ggml_is_quantized(w->type) && x->ne[1] > mat_vec_columns(w) && !tsg::bonsai_any_transform() && w->nb[0] == ggml_type_size(w->type)
            && w->ne[0] % ggml_blck_size(w->type) == 0 && (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_BF16)
            && x->nb[0] == ggml_type_size(x->type) && inkling_backend() != nullptr
            && tsg_rowinv_mmvq::supported(graph_backend(g), w->type))
        {
            ggml_tensor* q8 = inkling_node(g, tsg_rowinv_mmvq::quantize_kind, GGML_TYPE_I8,
                                           static_cast<std::int64_t>(tsg_rowinv_mmvq::quantized_bytes(x->ne[0], x->ne[1])), 1, 1, 1, { x });
            g->inkling_descs.back().cuda_compute = tsg_rowinv_mmvq::quantize;
            ggml_tensor* r = inkling_node(g, tsg_rowinv_mmvq::product_kind, GGML_TYPE_F32, w->ne[1], x->ne[1], 1, 1, { w, q8 });
            g->inkling_descs.back().cuda_compute = tsg_rowinv_mmvq::product;
            return r;
        }
#endif
        // Decode rows of a quantized matrix past its mat-vec width (mat_vec_columns) in products of at most that many.
        if (row_invariant(g) && decode_size(x->ne[1]) && x->ne[2] == 1 && x->ne[3] == 1 && w->ne[2] == 1 && w->ne[3] == 1
            && ggml_is_quantized(w->type) && x->ne[1] > mat_vec_columns(w) && !tsg::bonsai_any_transform())
        {
            const std::int64_t width = mat_vec_columns(w);
            ggml_tensor* xc = ggml_is_contiguous(x) ? x : ggml_cont(g->ctx, x);
            ggml_tensor* out = nullptr;
            for (std::int64_t c = 0; c < x->ne[1]; c += width)
            {
                const std::int64_t n = std::min(width, x->ne[1] - c);
                ggml_tensor* part = tsg_mul_mat(g->ctx, w, ggml_view_2d(g->ctx, xc, x->ne[0], n, xc->nb[1], static_cast<std::size_t>(c) * xc->nb[1]));
                if (prec != 0) ggml_prec_set_acc(part, static_cast<ggml_prec>(prec));
                out = out == nullptr ? part : ggml_concat(g->ctx, out, part, 1);
            }
            return out;
        }
        // The same for a batch of quantized weight matrices (a weight leaf viewed [ne0, rows, batch], each batch its own
        // columns: DeepSeek's grouped output LoRA): each matrix's decode rows in products of at most its mat-vec width.
        if (row_invariant(g) && decode_size(x->ne[1]) && w->ne[2] > 1 && x->ne[2] == w->ne[2] && x->ne[3] == 1 && w->ne[3] == 1
            && ggml_is_quantized(w->type) && x->ne[1] > mat_vec_columns(w) && !tsg::bonsai_any_transform())
        {
            const ggml_tensor* base = w;
            while (base->view_src != nullptr) base = base->view_src;
            if (Leaf* leaf = leaf_of(g, base); leaf != nullptr && leaf->role == LEAF_WEIGHT)
            {
                const std::int64_t width = mat_vec_columns(w);
                ggml_tensor* xc = ggml_is_contiguous(x) ? x : ggml_cont(g->ctx, x);
                ggml_tensor* out = nullptr;
                for (std::int64_t c = 0; c < x->ne[1]; c += width)
                {
                    const std::int64_t n = std::min(width, x->ne[1] - c);
                    ggml_tensor* part = tsg_mul_mat(g->ctx, w, ggml_view_3d(g->ctx, xc, x->ne[0], n, x->ne[2], xc->nb[1], xc->nb[2],
                                                                             static_cast<std::size_t>(c) * xc->nb[1]));
                    if (prec != 0) ggml_prec_set_acc(part, static_cast<ggml_prec>(prec));
                    out = out == nullptr ? part : ggml_concat(g->ctx, out, part, 1);
                }
                return out;
            }
        }
        ggml_tensor* r = weight_product_as_ggml(g, w, x, /*own*/ prec == 0);
        if (prec != 0) ggml_prec_set_acc(r, static_cast<ggml_prec>(prec));
        return r;
    }

    ggml_tensor* dense_rows(TsgGraph* g, ggml_tensor* w, ggml_tensor* x);
    int owned_kind(const ggml_tensor* t);
    tsg_dsv4_fused_desc* owned_desc(const ggml_tensor* t);

    // `own`: the product may be a node of TensorSharp's (dense_rows), which takes no accumulation precision of ggml's.
    ggml_tensor* weight_product_as_ggml(TsgGraph* g, ggml_tensor* w, ggml_tensor* x, bool own)
    {
        if (tsg::bonsai_any_transform())
        {
            const ggml_tensor* base = w;
            while (base->view_src != nullptr) base = base->view_src;
            if (Leaf* leaf = leaf_of(g, base); leaf != nullptr && leaf->role == LEAF_WEIGHT && leaf->data != nullptr
                && tsg::bonsai_weight_has_transform(leaf->data))
                return tsg::bonsai_mul_mat_memo(g->ctx, w, x, leaf->data, g->bonsai);
        }
        if (own)
            if (ggml_tensor* r = dense_rows(g, w, x)) return r;
        // ggml-cpu: weights it has no fast kernel for here (BF16 on ARM64; BF16 and NVFP4 prompt products on Apple).
        if (g_backend_type == BACKEND_TYPE_CPU)
        {
            const ggml_tensor* base = w->view_src != nullptr ? w->view_src : w;
            if (Leaf* leaf = leaf_of(g, base); leaf != nullptr && leaf->role == LEAF_WEIGHT)
                if (ggml_tensor* r = tsg::cpu_weight_product(g->ctx, w, x)) return r;
        }
        return tsg_mul_mat(g->ctx, w, x);
    }

    // The routes a row picks that ggml-metal's matrix-matrix expert product has a kernel for: kernel_mul_mm_id_map0_ne20_N
    // exists for these N only (src/ggml-metal/kernels/mul_mm.metal at d9fe7bf), its supports_op does not look at N, and a
    // product of another N on that path aborts the process when it is encoded ("kernel not found"), as top-3 routing did.
    bool metal_mul_mm_id_routes(std::int64_t n)
    {
        switch (n)
        {
        case 1: case 2: case 4: case 5: case 6: case 8: case 9: case 10: case 16: case 22: return true;
        default: return false;
        }
    }

    // ggml-metal takes the matrix-matrix path for a product of experts (ggml_metal_op_mul_mat_id_use_mm at d9fe7bf) from
    // 32 rows of routes on, over experts of 64 columns or more and at most 1024 of them; below it the mat-vec kernels take
    // any number of routes.
    bool metal_mul_mm_id_path(const ggml_tensor* as, const ggml_tensor* ids)
    {
        return as->ne[0] >= 64 && as->ne[2] <= 1024 && ids->ne[1] >= 32;
    }

    ggml_tensor* kq_experts(TsgGraph* g, ggml_tensor* as, ggml_tensor* b, ggml_tensor* ids);

    /// The product of experts (ggml_mul_mat_id: as [ne0, ne1, experts], b [ne0, 1 or routes, rows], ids [routes, rows]).
    /// On ggml-metal, where its matrix-matrix path has no kernel for the number of routes a row picks, every (route, row)
    /// runs as a row of its own with one route: ids [1, routes x rows], each its own input row (a per-route input as it
    /// lies, a shared one repeated for its routes), and the result [ne1, 1, routes x rows] is [ne1, routes, rows] as it
    /// lies. ggml-metal's kernel tiles a product's (route, row) entries by expert whatever the routes a row, so each is the
    /// same dot products over the same expert: the result is the one product's, at the one product's tiles. Everywhere
    /// else, and for the numbers the kernels exist for, the one product.
    ggml_tensor* experts_product(TsgGraph* g, ggml_tensor* as, ggml_tensor* b, ggml_tensor* ids)
    {
        ggml_context* ctx = g->ctx;
        const std::int64_t routes = ids->ne[0], rows = ids->ne[1];
        g->widest_product_rows = std::max(g->widest_product_rows, rows * ids->ne[2] * ids->ne[3]);
        // A step of few rows on ggml_metal: TensorSharp's kernels where they are faster (kq_experts).
        if (ggml_tensor* r = kq_experts(g, as, b, ids)) return r;
        // A row-invariant step's tokens (row_invariant): one product of a single token whose routes are every (route, row) of
        // the step, each with its own input row (a shared input repeated for its routes), ids [routes x rows, 1] and the
        // result [ne1, routes x rows, 1] read as [ne1, routes, rows]. ggml-cuda runs a token's routes as the one-token
        // mat-vec (a block of its four warps a route and row block), so every route is computed as it is when its token
        // decodes alone, in one launch (one a row had cost a launch per row and product).
        if (row_invariant(g) && decode_size(rows)
            && (b->ne[1] == 1 || b->ne[1] == routes) && b->ne[2] == rows && b->ne[3] == 1
            && ids->ne[2] == 1 && ids->ne[3] == 1)
        {
            ggml_tensor* flat_ids = ggml_reshape_2d(ctx, ggml_is_contiguous(ids) ? ids : ggml_cont(ctx, ids), routes * rows, 1);
            ggml_tensor* inputs = b->ne[1] == 1 ? ggml_repeat_4d(ctx, b, b->ne[0], routes, rows, 1)
                : ggml_is_contiguous(b) ? b : ggml_cont(ctx, b);
            ggml_tensor* r = tsg_mul_mat_id(ctx, as, ggml_reshape_3d(ctx, inputs, b->ne[0], routes * rows, 1), flat_ids);
            return ggml_reshape_3d(ctx, r, r->ne[0], routes, rows);
        }
        if (g_backend_type != BACKEND_TYPE_METAL || metal_mul_mm_id_routes(routes) || !metal_mul_mm_id_path(as, ids)
            || (b->ne[1] != 1 && b->ne[1] != routes))
            return tsg_mul_mat_id(ctx, as, b, ids);
        ggml_tensor* flat_ids = ggml_reshape_2d(ctx, ggml_is_contiguous(ids) ? ids : ggml_cont(ctx, ids), 1, routes * rows);
        ggml_tensor* inputs = b->ne[1] == 1 ? ggml_repeat_4d(ctx, b, b->ne[0], routes, rows, 1)
            : ggml_is_contiguous(b) ? b : ggml_cont(ctx, b);
        ggml_tensor* r = tsg_mul_mat_id(ctx, as, ggml_reshape_3d(ctx, inputs, b->ne[0], 1, routes * rows), flat_ids);
        return ggml_reshape_3d(ctx, r, r->ne[0], routes, rows);
    }

    /// Routed experts from host memory (tsg::HostMoeSegment): the graph pauses after the router's outputs, the
    /// host computes the experts into moe_out, and an accelerator tier registered for the gate stack
    /// (ggml_ops_moe_hot_tier.cpp) runs the routes it holds in the next segment.
    ggml_tensor* build_host_experts(TsgGraph* g, const int* s, int ns, const std::int64_t* ip, int nip, const float* fp, int nfp)
    {
        if (ns < 6) throw std::runtime_error("graph builder: host experts take x, ids, weights and three expert stacks");
        ggml_context* ctx = g->ctx;
        ggml_tensor* x = node_at(g, s[0]);
        ggml_tensor* ids = node_at(g, s[1]);
        ggml_tensor* weights = node_at(g, s[2]);
        Leaf* parts[3] = { leaf_of(g, node_at(g, s[3])), leaf_of(g, node_at(g, s[4])), leaf_of(g, node_at(g, s[5])) };
        for (Leaf* leaf : parts)
            if (leaf == nullptr || leaf->data == nullptr || leaf->role != LEAF_WEIGHT)
                throw std::runtime_error("graph builder: host experts need weight leaves with host data");
        const std::int64_t n = x->ne[0], T = ggml_nelements(x) / n, n_used = ids->ne[0];
        const ggml_tensor* gate = parts[0]->tensor;
        // ip[1]: the activation (0 silu(gate) * up, 2 gelu(gate) * up: Gemma 4; 3 relu(up)^2 over one projection: Nemotron-H,
        // srcs[3] and srcs[4] both name the up stack; 1 GPT-OSS's clamped SwiGLU, ggml_swiglu_oai at fp alpha and limit;
        // 4 DeepSeek V4.1's clamped SwiGLU: the gate clamped to (-inf, fp[1]], the up product to [-fp[1], fp[1]], then
        // silu(gate) * up, which the host kernels compute as activation 0 at HostMoeSegment::swiglu_limit; 5 Mistral 5's
        // relu(fp[1] tanh(up / fp[1]))^2 over one projection, activation 3 at that limit);
        // ip[2] = 1: srcs[3] is one fused [gate | up] stack (gate the first half of each expert's rows) and srcs[4] names it
        // again; ip[3] = 1 (activation 3): srcs[6] is each route's scale of its up product, applied before the square
        // ([1, n_used, T]); ip[4] = 1: srcs[6..8] are the experts' gate, up and down biases (F32 weight leaves [n_ff, E],
        // [n_ff, E], [n, E]; GPT-OSS). The read-ahead's sources follow them.
        const int activation = nip > 1 ? static_cast<int>(ip[1]) : 0;
        const bool fused_gate_up = nip > 2 && ip[2] != 0;
        const bool one_projection = activation == 3 || activation == 5;
        const bool route_up_scales = one_projection && nip > 3 && ip[3] != 0;
        const bool expert_biases = nip > 4 && ip[4] != 0;
        const std::int64_t scale_mask = nip > 5 ? ip[5] : 0;
        if (activation < 0 || activation > 5)
            throw std::runtime_error("graph builder: host experts take activation 0 (SwiGLU), 1 (GPT-OSS's clamped SwiGLU), 2 (GeGLU), "
                                     "3 (relu(up)^2), 4 (DeepSeek's clamped SwiGLU) or 5 (relu(limit tanh(up / limit))^2)");
        const float swiglu_limit = (activation == 4 || activation == 5) && fp != nullptr && nfp > 1 ? fp[1] : 0.0f;
        if ((activation == 4 || activation == 5) && !(swiglu_limit > 0.0f))
            throw std::runtime_error("graph builder: host experts of activation 4 or 5 take their limit (> 0) at fp[1]");
        if (activation == 4 && (fused_gate_up || expert_biases || scale_mask != 0))
            throw std::runtime_error("graph builder: DeepSeek's clamped SwiGLU host experts take separate gate and up stacks without "
                                     "biases or outer scales");
        if (one_projection && fused_gate_up) throw std::runtime_error("graph builder: relu(up)^2 host experts have no fused gate|up stack");
        if (route_up_scales && ns < 7) throw std::runtime_error("graph builder: host experts' up scales are srcs[6]");
        if (expert_biases && (route_up_scales || fused_gate_up || ns < 9))
            throw std::runtime_error("graph builder: host experts' biases are srcs[6..8], beside separate gate and up stacks");
        if (scale_mask != 0 && (activation != 0 || fused_gate_up || expert_biases || ns < 9 || (scale_mask & ~7) != 0))
            throw std::runtime_error("graph builder: host experts' outer scales are srcs[6..8], beside separate SwiGLU projections");
        const int ahead_at = route_up_scales ? 7 : expert_biases || scale_mask != 0 ? 9 : 6;
        const std::int64_t n_ff = fused_gate_up ? gate->ne[1] / 2 : gate->ne[1], experts = gate->ne[2];
        auto boundary = [&](ggml_tensor* t) {
            if (!ggml_is_contiguous(t)) t = ggml_cont(ctx, t);
            for (ggml_tensor* p = t; p != nullptr; p = p->view_src) ggml_set_output(p);
            return t;
        };
        tsg::HostMoeSegment hm;
        hm.layer = nip > 0 ? static_cast<int>(ip[0]) : 0;
        // ip[6] != 0: a tensor-parallel rank's seam whose output joins the rank's partial that the ranks sum (the routed experts
        // computed once, by the ranked runner from rank 0's inputs, rank 0 carrying them and the other ranks zeros:
        // tsg::tp_execute_plans, HostMoeSegment::tp_reduced).
        hm.tp_reduced = nip > 6 && ip[6] != 0 ? 1 : 0;
        auto& seam = g->seam_rows[{ n, T }];
        if (seam.first == nullptr)
        {
            seam.first = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, T);
            seam.second = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, T);
        }
        // The pause reads the FFN input from the shared rows (a copy ending this segment), not from a pinned output.
        hm.moe_in = ggml_cpy(ctx, ggml_reshape_2d(ctx, ggml_is_contiguous(x) ? x : ggml_cont(ctx, x), n, T), seam.first);
        hm.weights = boundary(ggml_reshape_2d(ctx, ggml_is_contiguous(weights) ? weights : ggml_cont(ctx, weights), n_used, T));
        // A router written as llama.cpp's chain (softmax, argsort top-k, get_rows, renormalise, scale) is one kernel on
        // ggml-metal, which declines it when a chain node is a graph output or the allocator reused the logits'
        // storage inside it. So contiguous ids (one row) are not pinned (ggml_set_output would flag the argsort):
        // views no node consumes hold the argsort's storage (ggml-alloc frees a view source only after its last
        // view is consumed). And a VIEW of the router weight - a bound constant the allocator never frees - reading
        // the logits as a second source keeps them allocated until after the chain: what ggml_backend_sched's alloc
        // deps do for a fused kernel's inputs, for this graph that gallocr allocates directly.
        ggml_tensor* keep_logits = nullptr;
        ggml_tensor* hold_ids = nullptr;
        if (ggml_is_contiguous(ids))
        {
            hold_ids = ggml_view_1d(ctx, ids, 1, 0);
            hm.sel_ids = ggml_view_2d(ctx, ids, n_used, T, ggml_row_size(ids->type, n_used), 0);
        }
        else
        {
            hm.sel_ids = boundary(ggml_reshape_2d(ctx, ggml_cont(ctx, ids), n_used, T));
        }
        if (const ggml_tensor* sort = ids->view_src; sort != nullptr && sort->op == GGML_OP_ARGSORT)
            if (ggml_tensor* soft = sort->src[0]; soft != nullptr && soft->op == GGML_OP_SOFT_MAX)
                if (ggml_tensor* logits = soft->src[0]; logits != nullptr && logits->op == GGML_OP_MUL_MAT)
                    if (Leaf* router = leaf_of(g, logits->src[0]); router != nullptr && router->role == LEAF_WEIGHT)
                    {
                        keep_logits = ggml_view_1d(ctx, router->tensor, 1, 0);
                        keep_logits->src[1] = logits;
                    }
        hm.moe_out = seam.second;
        void** data[3] = { &hm.gate_data, &hm.up_data, &hm.down_data };
        int* type[3] = { &hm.gate_type, &hm.up_type, &hm.down_type };
        std::int64_t* bytes[3] = { &hm.gate_bytes, &hm.up_bytes, &hm.down_bytes };
        for (int i = 0; i < 3; i++)
        {
            parts[i]->host_only = true;
            // The fused stack's second name, or the one projection's: no up stack of its own.
            if ((fused_gate_up || one_projection) && i == 1) continue;
            *data[i] = parts[i]->data;
            *type[i] = parts[i]->tensor->type;
            *bytes[i] = static_cast<std::int64_t>(parts[i]->bytes);
        }
        // The program's request, of the FP4 types these experts have: the shared decoder asks it of every decode step whatever its
        // weights are, and a path that does not take such products (the pinned window's, the prompt conveyor's) must not decline
        // a segment without any.
        for (const ggml_tensor* part : { parts[0]->tensor, parts[1]->tensor, parts[2]->tensor })
            hm.q8_fp4_activations |= g->q8_fp4_activations & tsg::fp4_activation_bit(part->type);
        if (one_projection)
        {
            // moe_ffn_host_experts' relu(up)^2 layout: the up projection in the gate slot (n_ff rows an expert), no up stack.
            hm.gate_ne0 = n; hm.gate_ne1 = n_ff;
            hm.up_data = nullptr; hm.up_type = 0; hm.up_ne0 = 0; hm.up_ne1 = 0; hm.up_bytes = 0;
            if (route_up_scales)
            {
                ggml_tensor* scales = node_at(g, s[6]);
                if (scales->type != GGML_TYPE_F32 || ggml_nelements(scales) != n_used * T)
                    throw std::runtime_error("graph builder: host experts' up scales are F32 [1, n_used, T]");
                hm.up_scales = boundary(ggml_reshape_2d(ctx, ggml_is_contiguous(scales) ? scales : ggml_cont(ctx, scales), n_used, T));
            }
        }
        else if (fused_gate_up)
        {
            // HostMoeSegment's fused layout: the gate stack holds [gate | up] (2 n_ff rows an expert), no up stack.
            hm.gate_ne0 = n; hm.gate_ne1 = 2 * n_ff;
            hm.up_data = nullptr; hm.up_type = 0; hm.up_ne0 = 0; hm.up_ne1 = 0; hm.up_bytes = 0;
        }
        else
        {
            hm.gate_ne0 = n; hm.gate_ne1 = n_ff;
            hm.up_ne0 = n; hm.up_ne1 = n_ff;
        }
        hm.down_ne0 = n_ff; hm.down_ne1 = n;
        if (expert_biases)
        {
            // The biases from their leaves' host bytes (the host adds them; no device copy is needed).
            const std::int64_t rows[3] = { n_ff, n_ff, n };
            const float** bias[3] = { &hm.gate_bias, &hm.up_bias, &hm.down_bias };
            for (int i = 0; i < 3; i++)
            {
                Leaf* leaf = leaf_of(g, node_at(g, s[6 + i]));
                if (leaf == nullptr || leaf->data == nullptr || leaf->role != LEAF_WEIGHT || leaf->tensor->type != GGML_TYPE_F32
                    || leaf->tensor->ne[0] != rows[i] || leaf->tensor->ne[1] != gate->ne[2] || !ggml_is_contiguous(leaf->tensor))
                    throw std::runtime_error("graph builder: host experts' biases are F32 weight leaves [rows, experts] with host data");
                *bias[i] = static_cast<const float*>(leaf->data);
            }
        }
        for (int i = 0; i < 3; ++i)
        {
            if ((scale_mask & (1 << i)) == 0) continue;
            Leaf* leaf = leaf_of(g, node_at(g, s[6 + i]));
            if (leaf == nullptr || leaf->data == nullptr || leaf->role != LEAF_WEIGHT || leaf->tensor->type != GGML_TYPE_F32
                || ggml_nelements(leaf->tensor) != experts || !ggml_is_contiguous(leaf->tensor))
                throw std::runtime_error("graph builder: host experts' outer scales are F32 weight leaves with one value per expert");
            leaf->host_only = true;
            hm.expert_scales[i] = static_cast<const float*>(leaf->data);
        }
        // 0: silu(gate) * up (4: after the clamps at swiglu_limit); 1: ggml_swiglu_oai; 2: gelu(gate) * up; 3: relu(up)^2 (5: bounded
        // at swiglu_limit)
        hm.activation = activation == 4 ? 0 : activation == 5 ? 3 : activation;
        hm.swiglu_limit = swiglu_limit;
        if (activation == 1)
        {
            hm.oai_alpha = fp != nullptr && nfp > 0 ? fp[0] : 1.702f;
            hm.oai_limit = fp != nullptr && nfp > 1 ? fp[1] : 7.0f;
        }
        hm.num_experts = static_cast<int>(experts);
        hm.n_used = static_cast<int>(n_used);
        hm.n_ff = static_cast<int>(n_ff);
        hm.seq_len = static_cast<int>(T);
        hm.hidden = static_cast<int>(n);
        ggml_tensor* hot = nullptr;
        // A verify-width step (2 to 8 rows) overlaps up to two window misses a row with the routes the slots hold: they
        // are read in the background and computed after a second cut that only waits for them (the wait segment
        // follows this pause, ending at the first group so it precedes the cut).
        tsg::HostMoeSegment overlap_wait;
        constexpr int overlap_routes = 2;
        // An accelerator tier's part runs gated products (host_moe_build_hot_part): the one-projection experts have none, and
        // it has neither the experts' biases nor GPT-OSS's clamped SwiGLU (the host computes every route of such a layer).
        // DeepSeek V4.1's clamped SwiGLU (activation 4) it clamps as the host does (hm.swiglu_limit: ggml_clamp on the gate
        // and up products, the limit in tsm_moe's arguments on Metal).
        // A prompt span past the window's split on unified memory keeps the tier through the prompt conveyor: the seam
        // computes the whole layer (host_moe_prompt_conveyor), so the graph builds no tier part for it.
        if (tsg::MoeHotTier* tier = one_projection || expert_biases || activation == 1 ? nullptr
                : tsg::moe_hot_tier_find(hm.gate_data))
        {
            if (tsg::host_moe_tier_conveys_prompt(*tier, hm))
                hm.prompt_tier = tier;
            else if (tier->num_experts == hm.num_experts && tsg::moe_pinned_window_takes_span(*tier, hm))
            {
                hm.hot_tier = tier;
                hm.tier_at_seam = true;
            }
            else if ((T <= tsg::host_moe_tier_max_rows(*tier) || tsg::host_moe_tier_takes_prompt(*tier, hm))
                && tier->num_experts == hm.num_experts && tier->count >= hm.n_used
                && tier->type[0] == hm.gate_type && tier->type[1] == hm.up_type && tier->type[2] == hm.down_type)
                hot = tsg::host_moe_build_hot_part(ctx, hm, hm.moe_in, *tier, tsg_mul_mat_id,
                    T >= 2 && T <= TSG_PRECISION_DECODE_COLUMNS ? overlap_routes : 0, nullptr, &overlap_wait);
        }
        // Strata's read-ahead (srcs 6 and 7: the next offloaded layer's router and gate stack): that router applied
        // to this layer's FFN input before the pause, so the seam reads the next tier's predicted misses into its
        // window while the accelerator works (moe_hot_tier_prefetch; moe_pinned_window_prefetch where the window is filled
        // from page-locked copies). Decode and verify widths only, where the next tier has a window to fill.
        if (ns >= ahead_at + 2)
        {
            Leaf* next_router = leaf_of(g, node_at(g, s[ahead_at]));
            Leaf* next_gate = leaf_of(g, node_at(g, s[ahead_at + 1]));
            if (next_router == nullptr || next_gate == nullptr || next_gate->data == nullptr || next_gate->role != LEAF_WEIGHT)
                throw std::runtime_error("graph builder: the read-ahead takes the next layer's router and gate stack leaves");
            next_gate->host_only = true;   // host experts' data, never bound
            // (Strata's kernels run every width; ggml's tier part here only a decode step's or a verify window's.)
            if ((hm.tsm_hot != nullptr || (hot != nullptr && T <= TSG_PRECISION_DECODE_COLUMNS)) && tsg::moe_tier_prefetch_k() > 0)
                if (tsg::MoeHotTier* next_tier = tsg::moe_hot_tier_find(next_gate->data))
                    if ((next_tier->places != nullptr || next_tier->cpu_visible) && next_tier->count > next_tier->fixed
                        && next_tier->num_experts == hm.num_experts)
                        hm.pred_next = boundary(tsg_mul_mat(ctx, next_router->tensor, hm.moe_in));   // [experts, T]
        }
        // The program reads the layer's result through a tensor of this pause's own (moe_out is the shape's shared rows), so
        // build() can tell a pause whose result nothing reads (drop_unread_host_moe). The view is a leaf over the same
        // memory: the graph's nodes are those the shared rows had.
        hm.result = hot != nullptr ? ggml_add(ctx, hm.moe_out, hot) : ggml_view_tensor(ctx, hm.moe_out);
        g->host_moe.push_back(hm);
        g->host_moe_holds.emplace_back(keep_logits, hold_ids);
        g->order.emplace_back(1, static_cast<int>(g->host_moe.size()) - 1);
        if (overlap_wait.io_wait)
        {
            g->host_moe.push_back(overlap_wait);
            g->host_moe_holds.emplace_back(nullptr, nullptr);
            g->order.emplace_back(1, static_cast<int>(g->host_moe.size()) - 1);
        }
        return hm.result;
    }

    ggml_tensor* try_selected_attention(TsgGraph* g, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, ggml_tensor* mask,
                                        float scale, std::int64_t width);
#if defined(TSG_GGML_USE_METAL)
    ggml_tensor* try_full_attention(TsgGraph* g, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, float scale);
    ggml_tensor* try_prompt_attention(TsgGraph* g, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, ggml_tensor* mask, float scale);
#endif
#if defined(TSG_GGML_USE_CUDA)
    ggml_backend_t inkling_backend();
    ggml_tensor* try_cuda_qsa_index_scores(TsgGraph* g, ggml_tensor* query, ggml_tensor* gathered,
                                         ggml_tensor* weights, ggml_tensor* visibility);
    ggml_tensor* try_cuda_prefill_index_bf16(TsgGraph* g, ggml_tensor* query, ggml_tensor* key,
                                              ggml_tensor* weights, ggml_tensor* visibility);
    ggml_tensor* try_cuda_qsa_selected_attention(TsgGraph* g, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v,
                                                ggml_tensor* mask, float scale, ggml_prec precision, std::int64_t width);

    bool cuda_qsa_attention_hint(const ggml_tensor* q, const ggml_tensor* k, const ggml_tensor* v,
                                const ggml_tensor* mask, std::int64_t width)
    {
        if (g_backend_type != BACKEND_TYPE_CUDA) return false;
        static const bool enabled = [] {
            const char* option = std::getenv("TS_GGML_CUDA_QSA_ATTENTION_HINT");
            return option != nullptr && std::strcmp(option, "1") == 0;
        }();
        // Upstream's d256, GQA 8 CUDA MMA gathers the union of eight queries, allocating
        // 8 * width cells. It chooses this variant once the cache is at least twice that.
        if (!enabled || width > INT_MAX || q->ne[0] != 256 || k->ne[0] != 256 || v->ne[0] != 256
            || q->ne[2] != 8 * k->ne[2] || q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1
            || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 || k->ne[2] != v->ne[2]
            || k->ne[1] != v->ne[1] || k->ne[1] % kFlashAttnKvStride != 0 || k->ne[1] < std::max<std::int64_t>(4096, 16 * width)
            || mask == nullptr || mask->op != GGML_OP_TOP_K_MASK || mask->type != GGML_TYPE_F16
            || mask->ne[0] != k->ne[1] || mask->ne[1] != q->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1)
            return false;
        for (const ggml_tensor* t : {q, k, v, mask})
            if (t->nb[1] % 16 != 0 || t->nb[2] % 16 != 0 || t->nb[3] % 16 != 0) return false;
        const ggml_tensor *picks = mask->src[1], *blocks = mask->src[3], *tail = mask->src[4];
        return picks != nullptr && blocks != nullptr && blocks->ne[0] == 4 && tail != nullptr && tail->ne[0] == 3
            && picks->ne[0] * blocks->ne[0] + tail->ne[0] <= width;
    }
#endif

    // GraphAttentionPrecision.ExactF32 (C#): every product of the attention in F32, operands included.
    constexpr std::int64_t kExactF32Attention = 11;
    // GraphAttentionPrecision.TensorCores: F16 operands, F32 scores, softmax and output (TensorSharp's tensor-core vision
    // attention where it applies, else GGML_PREC_F32).
    constexpr std::int64_t kTensorCoreAttention = 12;
    ggml_tensor* try_exact_f32_attention(TsgGraph* g, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, ggml_tensor* mask,
                                         ggml_tensor* sinks, float scale, std::int64_t width);

#if defined(TSG_GGML_USE_CUDA)
    ggml_tensor* try_tensor_core_attention(TsgGraph* g, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, float scale);
    ggml_tensor* fold_linear_add(TsgGraph* g, ggml_tensor* a, ggml_tensor* b);
    ggml_tensor* fold_linear_gelu(TsgGraph* g, ggml_tensor* a);
    ggml_tensor* fold_gated_residual(TsgGraph* g, ggml_tensor* a, ggml_tensor* b);
#endif

    // ggml_lightning_indexer as plain ggml ops, for a backend with no kernel for the shape (ggml-cuda runs 128-wide keys
    // with 4, 32 or 64 heads only, and aborts on others): every head's q.k, ReLU, the heads summed by their prescaled
    // weights, plus the mask. q [E, H, T, S], k [E, 1, KV, S], w [H, T, 1, S], mask [KV, T, 1, S'] F16 -> [KV, T, 1, S].
    // <paramref name="token_rows"/> (a row-invariant step, row_invariant): each token's H query rows their own product of
    // the keys (the keys broadcast over the tokens), as the token's one-row step computes them: ggml-cuda takes its
    // mat-vec for a few query rows, then tensor-core products (TF32 for F32, MMF up to 16 rows, cuBLAS with split K past
    // it), so a verify window's scores had rounded apart from its rows' one-row steps (RTX 4090) and a near tie in a
    // QSA selection then picked another block.
    ggml_tensor* lightning_indexer_explicit(ggml_context* ctx, ggml_tensor* q, ggml_tensor* k, ggml_tensor* w, ggml_tensor* mask,
                                            bool token_rows = false)
    {
        const std::int64_t E = q->ne[0], H = q->ne[1], T = q->ne[2], S = q->ne[3], KV = k->ne[2];
        ggml_tensor* keys = ggml_view_3d(ctx, k, E, KV, S, k->nb[2], k->nb[3], 0);                        // [E, KV, S]
        if (!ggml_is_contiguous(keys))
            keys = k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16 ? ggml_cont(ctx, keys) : ggml_cast(ctx, keys, GGML_TYPE_F32);
        ggml_tensor* qc = ggml_is_contiguous(q) ? q : ggml_cont(ctx, q);
        ggml_tensor* scores = token_rows
            ? ggml_relu(ctx, tsg_mul_mat(ctx, ggml_reshape_4d(ctx, keys, E, KV, 1, S), qc))                  // [KV, H, T, S]
            : ggml_relu(ctx, tsg_mul_mat(ctx, keys, ggml_reshape_3d(ctx, qc, E, H * T, S)));               // [KV, H*T, S]
        scores = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, scores, KV, H, T, S), 1, 0, 2, 3));  // [H, KV, T, S]
        ggml_tensor* weights = ggml_reshape_4d(ctx, ggml_is_contiguous(w) ? w : ggml_cont(ctx, w), H, 1, T, S);
        ggml_tensor* summed = ggml_reshape_4d(ctx, tsg_mul_mat(ctx, scores, weights), KV, T, 1, S);        // [KV, T, 1, S]
        return ggml_add(ctx, summed, ggml_cast(ctx, mask, GGML_TYPE_F32));
    }

    // ---- DeepSeek V4/V4.1's ops (GraphOp.HcComb, HcPre, HcPost, QuantRound, PoolMax1d) ----

    // Once a process per message: a lowering that leaves ggml's kernel (or the device) for a slower form says so.
    void warn_once(std::atomic<bool>& said, const std::string& message)
    {
        if (!said.exchange(true)) std::fprintf(stderr, "[graph builder] %s\n", message.c_str());
    }

    void require_f32(const ggml_tensor* t, const char* op, const char* what)
    {
        if (t == nullptr || t->type != GGML_TYPE_F32)
            throw std::runtime_error(std::string("graph builder: ") + op + "'s " + what + " must be F32");
    }

    std::string shape_of(const ggml_tensor* t)
    {
        return "[" + std::to_string(t->ne[0]) + ", " + std::to_string(t->ne[1]) + ", " + std::to_string(t->ne[2]) + ", "
            + std::to_string(t->ne[3]) + "]";
    }

    // The streams a mixes width (2 + hc) hc describes, or 0.
    std::int64_t hc_streams(std::int64_t width)
    {
        for (std::int64_t i = 1; i * i + 2 * i <= width; i++)
            if ((2 + i) * i == width) return i;
        return 0;
    }

    // ggml_dsv4_hc_comb's arithmetic as plain ggml ops (any hc; ggml's op asserts hc == 4): the comb logits, softmax over
    // dst plus eps, then every dst row over src and, iterations 1 .. iters - 1, every src column over dst and the rows again.
    ggml_tensor* hc_comb_explicit(ggml_context* ctx, ggml_tensor* mixes, ggml_tensor* scale, ggml_tensor* base, std::int64_t hc,
                                  float eps, int iters)
    {
        const std::int64_t n = mixes->ne[1], cells = hc * hc;
        ggml_tensor* logits = ggml_view_2d(ctx, mixes, cells, n, mixes->nb[1], static_cast<std::size_t>(2 * hc) * mixes->nb[0]);
        logits = ggml_mul(ctx, logits, ggml_view_1d(ctx, scale, 1, 2 * scale->nb[0]));
        logits = ggml_add(ctx, logits, ggml_view_1d(ctx, base, cells, static_cast<std::size_t>(2 * hc) * base->nb[0]));
        ggml_tensor* c = ggml_soft_max(ctx, ggml_reshape_3d(ctx, ggml_cont(ctx, logits), hc, hc, n));   // [dst, src, n]
        c = ggml_scale_bias(ctx, c, 1.0f, eps);
        auto rows = [&](ggml_tensor* x) {   // every dst row over its src entries
            ggml_tensor* t = ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3));                       // [src, dst, n]
            t = ggml_div(ctx, t, ggml_scale_bias(ctx, ggml_sum_rows(ctx, t), 1.0f, eps));
            return ggml_cont(ctx, ggml_permute(ctx, t, 1, 0, 2, 3));                                 // [dst, src, n]
        };
        c = rows(c);
        for (int i = 1; i < iters; i++)
        {
            c = ggml_div(ctx, c, ggml_scale_bias(ctx, ggml_sum_rows(ctx, c), 1.0f, eps));            // every src column
            c = rows(c);
        }
        return c;
    }

    ggml_tensor* build_hc_comb(TsgGraph* g, ggml_tensor* mixes, ggml_tensor* scale, ggml_tensor* base, int iters, float eps)
    {
        ggml_context* ctx = g->ctx;
        require_f32(mixes, "HcComb", "mixes"); require_f32(scale, "HcComb", "scale"); require_f32(base, "HcComb", "base");
        const std::int64_t width = mixes->ne[0], hc = hc_streams(width);
        if (hc == 0) throw std::runtime_error("graph builder: HcComb's mixes width " + std::to_string(width) + " is no (2 + hc) hc");
        if (iters < 1) throw std::runtime_error("graph builder: HcComb takes one Sinkhorn iteration at least");
        if (ggml_nelements(scale) < 3 || ggml_nelements(base) != width)
            throw std::runtime_error("graph builder: HcComb's scale " + shape_of(scale) + " (3 values at least) or base " + shape_of(base)
                                     + " (the mixes width) does not fit");
        const std::int64_t n = ggml_nelements(mixes) / width;
        if (!ggml_is_contiguous(mixes)) mixes = ggml_cont(ctx, mixes);
        mixes = ggml_reshape_2d(ctx, mixes, width, n);
        if (!ggml_is_contiguous(scale)) scale = ggml_cont(ctx, scale);
        scale = ggml_reshape_1d(ctx, scale, ggml_nelements(scale));
        if (!ggml_is_contiguous(base)) base = ggml_cont(ctx, base);
        base = ggml_reshape_1d(ctx, base, width);
        if (hc == 4)
        {
            ggml_tensor* comb = ggml_dsv4_hc_comb(ctx, mixes, scale, base, eps, iters);
            ggml_backend_t backend = graph_backend(g);
            if (backend == nullptr || ggml_backend_supports_op(backend, comb)) return comb;
        }
        static std::atomic<bool> said{false};
        warn_once(said, "HcComb with hc = " + std::to_string(hc) + " runs as ggml ops (softmax, sums and divisions over "
                  + std::to_string(iters) + " Sinkhorn iterations): ggml_dsv4_hc_comb takes hc = 4 on a backend with its kernel only");
        return hc_comb_explicit(ctx, mixes, scale, base, hc, eps, iters);
    }

    // ggml_dsv4_hc_pre, or (a backend without the kernel for these operands) the batched product over the stream axis the
    // legacy DeepSeek graph built: x^T [hc, n_embd, n] times weights [hc, 1, n].
    ggml_tensor* build_hc_pre(TsgGraph* g, ggml_tensor* x, ggml_tensor* w)
    {
        ggml_context* ctx = g->ctx;
        require_f32(x, "HcPre", "x"); require_f32(w, "HcPre", "weights");
        const std::int64_t e = x->ne[0], hc = x->ne[1], n = x->ne[2];
        if (x->ne[3] != 1 || ggml_nelements(w) != hc * n || w->ne[0] != hc)
            throw std::runtime_error("graph builder: HcPre's x " + shape_of(x) + " and weights " + shape_of(w) + " do not fit");
        if (w->ne[1] != n || w->ne[2] != 1 || w->ne[3] != 1)
            w = ggml_reshape_2d(ctx, ggml_is_contiguous(w) ? w : ggml_cont(ctx, w), hc, n);
        ggml_tensor* pre = ggml_dsv4_hc_pre(ctx, x, w);
        ggml_backend_t backend = graph_backend(g);
        if (backend == nullptr || ggml_backend_supports_op(backend, pre)) return pre;
        static std::atomic<bool> said{false};
        warn_once(said, "HcPre with hc = " + std::to_string(hc) + " runs as a batched product over the streams (a transposed copy "
                  "of x): this backend has no ggml_dsv4_hc_pre kernel for the operands");
        ggml_tensor* xt = ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3));                     // [hc, n_embd, n]
        ggml_tensor* out = tsg_mul_mat(ctx, xt, ggml_reshape_3d(ctx, ggml_is_contiguous(w) ? w : ggml_cont(ctx, w), hc, 1, n));
        return ggml_reshape_2d(ctx, out, e, n);
    }

    // ggml_dsv4_hc_post, or the legacy graph's product form: the rank-one x post term plus residual^T times comb^T.
    ggml_tensor* build_hc_post(TsgGraph* g, ggml_tensor* x, ggml_tensor* residual, ggml_tensor* post, ggml_tensor* comb)
    {
        ggml_context* ctx = g->ctx;
        require_f32(x, "HcPost", "x"); require_f32(residual, "HcPost", "residual"); require_f32(post, "HcPost", "post");
        if (comb != nullptr) require_f32(comb, "HcPost", "comb");
        const std::int64_t e = residual->ne[0], hc = residual->ne[1], n = residual->ne[2];
        if (residual->ne[3] != 1 || ggml_nelements(x) != e * n || x->ne[0] != e || ggml_nelements(post) != hc * n
            || post->ne[0] != hc || (comb != nullptr && (ggml_nelements(comb) != hc * hc * n || comb->ne[0] != hc || comb->ne[1] != hc)))
            throw std::runtime_error("graph builder: HcPost's x " + shape_of(x) + ", residual " + shape_of(residual) + ", post "
                                     + shape_of(post) + (comb != nullptr ? ", comb " + shape_of(comb) : std::string()) + " do not fit");
        // Operands of the op's extents as they are (ggml reads their strides), others reshaped from a contiguous copy.
        auto as = [&](ggml_tensor* t, std::int64_t a, std::int64_t b, std::int64_t c) {
            if (t->ne[0] == a && t->ne[1] == b && t->ne[2] == c && t->ne[3] == 1) return t;
            return ggml_reshape_3d(ctx, ggml_is_contiguous(t) ? t : ggml_cont(ctx, t), a, b, c);
        };
        x = as(x, e, n, 1);
        post = as(post, hc, n, 1);
        if (comb != nullptr) comb = as(comb, hc, hc, n);
        ggml_tensor* out = ggml_dsv4_hc_post(ctx, x, residual, post, comb);
        ggml_backend_t backend = graph_backend(g);
        if (backend == nullptr || ggml_backend_supports_op(backend, out)) return out;
        static std::atomic<bool> said{false};
        warn_once(said, "HcPost with hc = " + std::to_string(hc) + " runs as ggml ops (a repeat of x, a transposed copy of comb "
                  "and a product a token): this backend has no ggml_dsv4_hc_post kernel for the operands");
        // x post as a repeat and a broadcast multiply, and the streams' mix as one matrix-vector product a (token, dst):
        // residual^T [src, e, t] against comb's src column [src, 1, dst + hc t] (ggml-vulkan's matrix-matrix product of two F32
        // operands rounds them to F16: 6e-4 of the result).
        ggml_tensor* x3 = ggml_reshape_3d(ctx, ggml_is_contiguous(x) ? x : ggml_cont(ctx, x), e, 1, n);
        ggml_tensor* p3 = ggml_reshape_3d(ctx, ggml_is_contiguous(post) ? post : ggml_cont(ctx, post), 1, hc, n);
        ggml_tensor* outer = ggml_mul(ctx, ggml_repeat(ctx, x3, residual), p3);                  // [e, hc, n]
        if (comb == nullptr) return ggml_add(ctx, outer, residual);
        ggml_tensor* rt = ggml_cont(ctx, ggml_permute(ctx, residual, 1, 0, 2, 3));              // [hc (src), e, n]
        ggml_tensor* ct = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, comb, 1, 0, 2, 3)), hc, 1, hc * n);   // [src, 1, dst + hc t]
        ggml_tensor* mixed = ggml_reshape_3d(ctx, tsg_mul_mat(ctx, rt, ct), e, hc, n);         // [e, 1, dst + hc t] -> [e, hc, n]
        return ggml_add(ctx, outer, mixed);
    }

#if defined(TSG_GGML_USE_CUDA)
    ggml_backend_t inkling_backend();

    // What TensorSharp's own step kernels take from ggml on ggml_cuda, a bit each: TS_METAL_STEP_KERNELS's for the same parts.
    // TS_CUDA_STEP_KERNELS=0 turns them off, another number is the parts to run.
    enum CudaStepPart : int
    {
        CUDA_STEP_MOE = 2,         // the routed experts of a layer without a gate matrix (tsg_routed_experts.h)
        CUDA_STEP_HC = 4,          // a residual of three streams (tsg_wide_residual.h)
        CUDA_STEP_DELTA_NET = 8,   // gated delta-product layers (tsg_delta_product.h)
        CUDA_STEP_PRODUCTS = 16,   // the dense products of a few rows, in the programs that ask for it (tsg_grouped_products.h)
    };
    bool cuda_step_takes(CudaStepPart part)
    {
        static const int mask = [] { const char* e = std::getenv("TS_CUDA_STEP_KERNELS"); return e != nullptr && *e != 0 ? std::atoi(e) : ~0; }();
        return (mask & part) != 0 && inkling_backend() != nullptr;
    }
    // Whether a tensor starts where a kernel may load four floats at a time (what the graph's allocator places does).
    bool f32_aligned(const ggml_tensor* t) { return t->view_src == nullptr || t->view_offs % 16 == 0; }
#endif

    // A TensorSharp-owned graph op (TSG_GRAPH_QUANT_ROUND, TSG_GRAPH_POOL_MAX_1D) as a GGML_OP_CUSTOM node whose userdata is its
    // descriptor: the CPU backend runs tsg_dsv4_fused_cpu itself (every thread), ggml_cuda the fused-op backend's kernels,
    // ggml_metal TensorSharp's Metal kernels (tsg_metal_graph_ops.h) and ggml_vulkan the same CPU code on the host
    // (run_owned_offload). Refused where none of those is available.
    ggml_tensor* owned_node(TsgGraph* g, int kind, std::int64_t ne0, std::int64_t ne1, std::int64_t ne2, std::int64_t ne3,
                            const std::vector<ggml_tensor*>& args, int i0, const char* what, ggml_type type = GGML_TYPE_F32)
    {
        switch (g_backend_type)
        {
        case BACKEND_TYPE_CPU:
            break;
#if defined(TSG_GGML_USE_CUDA)
        case BACKEND_TYPE_CUDA:
            if (inkling_backend() == nullptr)
                throw std::runtime_error(std::string("graph builder: ") + what + " on ggml_cuda needs TensorSharp's fused-op backend, "
                                         "which this device could not make (no memory for its cuBLAS handle)");
            break;
#endif
#if defined(TSG_GGML_USE_METAL)
        case BACKEND_TYPE_METAL:
            if (!tsg::metal_graph_ops_available(graph_backend(g)))
                throw std::runtime_error(std::string("graph builder: ") + what + "'s Metal kernels do not compile on this device");
            break;
#endif
        case BACKEND_TYPE_VULKAN:
        {
            static std::atomic<bool> said{false};
            warn_once(said, std::string(what) + " (and TensorSharp's other own graph ops) on ggml_vulkan run on the host: TensorSharp has no "
                      "Vulkan kernels, so each such node waits for the device, reads its operands back and uploads its result");
            break;
        }
        default:
            throw std::runtime_error(std::string("graph builder: ") + what + " has no kernel on this backend");
        }
        g->owned_descs.emplace_back();
        tsg_dsv4_fused_desc& d = g->owned_descs.back();
        d.kind = kind;
        d.i0 = i0;
        if (args.size() > GGML_MAX_SRC) throw std::runtime_error(std::string("graph builder: ") + what + " has more operands than a node");
        ggml_tensor* a[GGML_MAX_SRC];
        int n = 0;
        for (ggml_tensor* t : args)
            if (t != nullptr) a[n++] = t;   // optional operands come last
        // (A node has room for one operand more than ggml_custom_4d takes.)
        ggml_tensor* out = ggml_custom_4d(g->ctx, type, ne0, ne1, ne2, ne3, a, std::min(n, GGML_MAX_SRC - 1), tsg_dsv4_fused_cpu, GGML_N_TASKS_MAX, &d);
        if (n == GGML_MAX_SRC) out->src[n - 1] = a[n - 1];
        if (graph_node_profile_enabled()) ggml_set_name(out, what);   // the profile's rows go by it
        g->owned_nodes++;
        return out;
    }

    // The tokens and cache cells from which tsg_metal_gqa_attn.h's attention takes a grouped-query attention from ggml-metal: a
    // one-token step runs as fast on ggml's kernel (Muse-Glimmer 1.5, M5 Pro: 18.15 against 17.95 tok/s behind 5K tokens, 17.34
    // against 17.44 behind 20K).
    constexpr std::int64_t kGqaAttentionTokens = 4, kGqaAttentionCells = 1024;

    // A weight in the device's memory, or a part of one.
    [[maybe_unused]] bool resident_weight(TsgGraph* g, const ggml_tensor* w)
    {
        while (w->view_src != nullptr) w = w->view_src;
        const Leaf* leaf = leaf_of(g, w);
        return leaf != nullptr && leaf->role == LEAF_WEIGHT && !leaf->host_only;
    }

    // The rows u under act = relu(limit tanh(u / limit))^2 (Mistral 5's experts); null for anything else.
    [[maybe_unused]] ggml_tensor* clamped_squared_relu_of(const ggml_tensor* act, float& limit)
    {
        const auto unary = [](const ggml_tensor* t, ggml_unary_op op) { return t != nullptr && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op; };
        const auto scaled = [](const ggml_tensor* t) { return t != nullptr && t->op == GGML_OP_SCALE && ggml_get_op_params_f32(t, 1) == 0.0f; };
        if (act->op != GGML_OP_SQR || !unary(act->src[0], GGML_UNARY_OP_RELU)) return nullptr;
        const ggml_tensor* bounded = act->src[0]->src[0];
        if (!scaled(bounded) || !unary(bounded->src[0], GGML_UNARY_OP_TANH) || !scaled(bounded->src[0]->src[0])) return nullptr;
        const ggml_tensor* small = bounded->src[0]->src[0];
        limit = ggml_get_op_params_f32(bounded, 0);
        return limit > 0.0f && std::fabs(limit * ggml_get_op_params_f32(small, 0) - 1.0f) < 1e-6f && small->src[0]->type == GGML_TYPE_F32 ? small->src[0] : nullptr;
    }

    // ---- a prompt step's routed experts on ggml_metal (tsg_metal_prompt_experts.h)

#if defined(TSG_GGML_USE_METAL)
    // The rows from which a step's routed experts run on TensorSharp's tiles: past those of a few-row step (tsg_metal_step.h), as its
    // dense products do. ggml-metal leaves its row-by-row kernels for matrix products of half rows from 32 rows on
    // (ggml_metal_op_mul_mat_id_use_mm: 32 rows, 64 inputs). On an M5 Pro, with 8 of 256 experts a row, the tiles are 1.5 to 2.4
    // times as fast as its row-by-row kernels at 24 rows, 1.5 to 1.7 times as fast as its matrix products with K-quants (1.9 to 2.1
    // times at 4,096 rows) and 1.25 times with Q4_0 (1.5).
    constexpr std::int64_t kPromptExpertsRows = 17, kPromptExpertsInputs = 64;

#endif

#if defined(TSG_GGML_USE_METAL)
    ggml_tensor* half_rows_beside(TsgGraph* g, const ggml_tensor* x);
    ggml_tensor* half_rows_of(TsgGraph* g, ggml_tensor* x);
    float hc_normed_most(TsgGraph* g, const ggml_tensor* gamma, std::int64_t hidden);
    float hc_mix_unit(float most);
#endif

    // GraphFusion.MoeWeightedReduce over the experts of a layer without a gate matrix on ggml_cuda, down(relu(limit tanh(up x / limit))^2) of
    // every route times its weight, a row's routes summed in their order: one node (TSG_ROUTED_EXPERTS, tsg_routed_experts.h) in place of two products
    // of experts, their activation's six ops and the sum. False, and the region's own ops: other experts, stacks of formats without a kernel or not in the
    // device's memory, or a device before Ampere.
    bool try_lower_routed_experts(TsgGraph* g, int kind, const int* s, int ns, std::vector<ggml_tensor*>& results)
    {
        if (kind != FUSED_MOE_WEIGHTED_REDUCE || ns != 2 || g_backend_type != BACKEND_TYPE_CUDA) return false;
#if defined(TSG_GGML_USE_CUDA)
        if (g->wide_token_products || g->dit_regions > 0 || g->fast_convs > 0 || !cuda_step_takes(CUDA_STEP_MOE)) return false;
        // A product of experts as experts_product makes it: the routes' own, or a row-invariant step's, one token with every route of the step.
        struct Product { ggml_tensor *stack = nullptr, *rows = nullptr, *ids = nullptr; };
        const auto product_of = [](ggml_tensor* t) -> Product {
            const auto behind = [](ggml_tensor* v, ggml_op op) { return v->op == op ? v->src[0] : v; };
            ggml_tensor* p = behind(t, GGML_OP_RESHAPE);
            if (p->op != GGML_OP_MUL_MAT_ID || ggml_get_op_params_i32(p, 1) != GGML_HINT_NONE || ggml_prec_get_acc(p) != GGML_PREC_UNDEFINED
                || ggml_prec_get_src(p, 1) != GGML_PREC_UNDEFINED)
                return {};
            if (p == t) return { p->src[0], p->src[1], p->src[2] };
            return { p->src[0], behind(behind(p->src[1], GGML_OP_RESHAPE), GGML_OP_REPEAT), behind(behind(p->src[2], GGML_OP_RESHAPE), GGML_OP_CONT) };
        };
        ggml_tensor *made = node_at(g, s[0]), *weights = node_at(g, s[1]);
        const Product down = product_of(made);
        if (down.stack == nullptr) return false;
        float limit = 0.0f;
        ggml_tensor* activated = clamped_squared_relu_of(down.rows, limit);
        const Product up = activated != nullptr ? product_of(activated) : Product{};
        if (up.stack == nullptr || up.ids != down.ids) return false;
        ggml_tensor *first = up.stack, *second = down.stack, *x = up.rows, *ids = up.ids;
        tsg::RoutedExperts of{ first->ne[0], first->ne[1], first->ne[2], ids->ne[1], ids->ne[0], static_cast<int>(first->type), static_cast<int>(second->type) };
        of.alone = row_invariant(g) && decode_size(of.rows);
        const auto stack = [&](const ggml_tensor* w) {
            return resident_weight(g, w) && w->ne[3] == 1 && w->nb[1] == ggml_row_size(w->type, w->ne[0]) && w->nb[2] == w->nb[1] * static_cast<std::size_t>(w->ne[1]);
        };
        const auto routed = [&](const ggml_tensor* t, std::int64_t n) { return t->ne[0] == n && t->ne[1] == of.used && t->ne[2] == of.rows && t->ne[3] == 1; };
        if (!stack(first) || !stack(second) || !routed(made, of.hidden) || !routed(activated, of.inner) || second->ne[0] != of.inner || second->ne[1] != of.hidden || second->ne[2] != of.experts
            || x->type != GGML_TYPE_F32 || x->ne[0] != of.hidden || x->ne[1] != 1 || x->ne[2] != of.rows || x->ne[3] != 1 || ids->type != GGML_TYPE_I32
            || ids->ne[2] != 1 || ids->ne[3] != 1 || ids->nb[0] != sizeof(std::int32_t) || ids->nb[1] % sizeof(std::int32_t) != 0 || weights->type != GGML_TYPE_F32
            || ggml_nelements(weights) != of.used * of.rows || !tsg::cuda_routed_experts_take(graph_backend(g), of))
            return false;
        if (!ggml_is_contiguous(x) || !f32_aligned(x)) x = ggml_cont(g->ctx, x);
        if (!ggml_is_contiguous(weights)) weights = ggml_cont(g->ctx, weights);
        ggml_tensor* node = owned_node(g, TSG_ROUTED_EXPERTS, of.hidden, of.rows + tsg::cuda_routed_experts_work_rows(graph_backend(g), of), 1, 1, { x, ids, weights, first, second }, of.alone ? 1 : 0,
                                       "a mixture layer's routed experts");
        g->owned_descs.back().f0 = limit;
        g->owned_descs.back().cuda_compute = tsg::cuda_routed_experts_run;
        g_expert_nodes.fetch_add(1, std::memory_order_relaxed);
        results = { ggml_view_2d(g->ctx, node, of.hidden, of.rows, node->nb[1], 0) };
        return true;
#else
        (void) g; (void) s; (void) results;
        return false;
#endif
    }

    // GraphFusion.MoeSelect of a step of 2 to 64 rows whose routes stay on the device (Ip[5]), behind the product of a router's F32 matrix: that product, every
    // row's picks and their weights as one node (TSG_METAL_FEW_ROUTES) in place of the product, the scores, the bias, the sort, the gather, the sum and the
    // division. ggml-metal has most of them in one kernel too, but in an encoder of its own, which the kernels on either side of it wait for.
    bool try_lower_picks(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip, const float* fp, int nfp, std::vector<ggml_tensor*>& results)
    {
        if (kind != FUSED_MOE_SELECT || nip < 6 || ip[5] != 1 || nfp < 1 || g_backend_type != BACKEND_TYPE_METAL) return false;
#if defined(TSG_GGML_USE_METAL)
        const std::int64_t routes = ip[0], gating = ip[2], biased = ip[3];
        if (g->ranked || g->wide_token_products || g->dit_regions > 0 || g->fast_convs > 0 || ip[4] != 0 || gating < 0 || gating > 2 || biased < 0 || biased > 2
            || ns != (biased != 0 ? 2 : 1))
            return false;
        ggml_tensor *logits = node_at(g, s[0]), *bias = biased != 0 ? node_at(g, s[1]) : nullptr;
        const auto halves = g->float_rows.find(logits);   // (more than 16 rows: a product of half rows)
        if (halves == g->float_rows.end() && logits->op != GGML_OP_MUL_MAT) return false;
        ggml_tensor* x = halves != g->float_rows.end() ? halves->second : logits->src[1];
        if (logits->ne[2] != 1 || logits->ne[3] != 1 || !resident_weight(g, logits->src[0]) || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float)
            || (bias != nullptr && (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) || ggml_nelements(bias) != logits->ne[0])))
            return false;
        const std::int64_t experts = logits->ne[0], rows = logits->ne[1];
        if (!tsg::metal_few_routes_takes(logits->src[0], rows, routes) || !tsg::metal_step_available(graph_backend(g), tsg::METAL_STEP_MOE)
            || !tsg::metal_few_rows_available(graph_backend(g)) || !tsg::metal_graph_ops_available(graph_backend(g)))
            return false;
        ggml_tensor* node = owned_node(g, TSG_METAL_FEW_ROUTES, routes, 2 * rows + tsg::metal_few_routes_rows(experts, rows, routes), 1, 1, { x, logits->src[0], bias },
                                       static_cast<int>(routes), "a step's router", GGML_TYPE_I32);
        tsg_dsv4_fused_desc& d = g->owned_descs.back();
        d.i1 = static_cast<int>(gating);
        d.i2 = static_cast<int>(biased);
        d.i3 = ip[1] != 0 ? 1 : 0;
        d.f0 = 6.103515625e-5f;   // the least sum (StandardDecoderModel.EmitRouteWeights)
        d.f1 = fp[0];
        ggml_tensor* weights = ggml_view_3d(g->ctx, node, 1, routes, rows, sizeof(float), node->nb[1], static_cast<std::size_t>(rows) * node->nb[1]);
        weights->type = GGML_TYPE_F32;
        results = { ggml_view_2d(g->ctx, node, routes, rows, node->nb[1], 0), weights };
        return true;
#else
        (void) g; (void) s; (void) ns; (void) ip; (void) fp; (void) results;
        return false;
#endif
    }

    // GraphFusion.MoeWeightedReduce over a step's experts. Over a prompt step's gated ones: down(activation(gate x) * (up x)) of every route times its
    // weight, a row's routes summed in their order, as one node (TSG_GRAPH_PROMPT_EXPERTS) in place of three products of experts, the
    // activation, the weights' product and the chain of sums; or over experts of one projection, down(relu(limit tanh(up x / limit))^2), which
    // a step of up to 64 rows has a node for too (TSG_METAL_FEW_EXPERTS). False, and the region's own ops, where a step of gated experts is
    // short, the stacks are of other formats, something else stands between the products, or the device has no tensor API.
    bool try_lower_prompt_experts(TsgGraph* g, int kind, const int* s, int ns, std::vector<ggml_tensor*>& results)
    {
        if (kind != FUSED_MOE_WEIGHTED_REDUCE || ns != 2 || g_backend_type != BACKEND_TYPE_METAL) return false;
#if defined(TSG_GGML_USE_METAL)
        // Not in a graph whose run takes no nodes of TensorSharp's own (run selection: a rank's, a DiT's, platform convolutions).
        if (g->ranked || g->wide_token_products || g->dit_regions > 0 || g->fast_convs > 0) return false;
        ggml_tensor *down = node_at(g, s[0]), *weights = node_at(g, s[1]);
        ggml_tensor *stack = down->src[0], *act = down->src[1], *ids = down->src[2];
        if (down->op != GGML_OP_MUL_MAT_ID || (act->op != GGML_OP_GLU && act->op != GGML_OP_SQR) || act->type != GGML_TYPE_F32) return false;
        bool few = act->op == GGML_OP_SQR && ids->ne[1] <= tsg::kMetalFewExpertsRows && tsg::metal_step_available(graph_backend(g), tsg::METAL_STEP_MOE)
            && tsg::metal_few_rows_available(graph_backend(g)) && ggml_nelements(ids) <= tsg::metal_few_experts_pairs();   // tsg_metal_few_rows.h
        const bool many = ids->ne[1] >= kPromptExpertsRows && tsg::metal_prompt_experts_available(graph_backend(g));
        if ((!few && !many) || !tsg::metal_graph_ops_available(graph_backend(g))) return false;
        const auto plain = [&](const ggml_tensor* t) {   // a product of these routes at ggml's own precisions
            return t->op == GGML_OP_MUL_MAT_ID && t->src[2] == ids && ggml_get_op_params_i32(t, 1) == GGML_HINT_NONE
                && ggml_prec_get_acc(t) == GGML_PREC_UNDEFINED && ggml_prec_get_src(t, 1) == GGML_PREC_UNDEFINED;
        };

        // The activation, its operands past the clamps of a clamped SwiGLU (the gate to (-inf, limit], up to [-limit, limit]).
        float limit = 0.0f;
        const bool squared = act->op == GGML_OP_SQR;
        const ggml_glu_op glu = squared ? GGML_GLU_OP_COUNT : ggml_get_glu_op(act);
        if (!squared && ((glu != GGML_GLU_OP_SWIGLU && glu != GGML_GLU_OP_GEGLU) || ggml_get_op_params_i32(act, 1) != 0)) return false;   // (or swapped)
        const int activation = squared ? 2 : glu == GGML_GLU_OP_GEGLU ? 1 : 0;
        ggml_tensor *gated = squared ? clamped_squared_relu_of(act, limit) : act->src[0];
        ggml_tensor *upped = squared ? gated : act->src[1];     // upped null: [gate | up] rows of one product
        if (gated == nullptr) return false;
        if (activation == 0 && upped != nullptr && gated->op == GGML_OP_CLAMP && upped->op == GGML_OP_CLAMP)
        {
            limit = ggml_get_op_params_f32(gated, 1);
            if (ggml_get_op_params_f32(gated, 0) != -INFINITY || !(limit > 0.0f) || ggml_get_op_params_f32(upped, 0) != -limit
                || ggml_get_op_params_f32(upped, 1) != limit)
                return false;
            gated = gated->src[0];
            upped = upped->src[0];
        }
        if (!plain(down) || !plain(gated) || (upped != nullptr && (!plain(upped) || upped->src[1] != gated->src[1]))) return false;

        ggml_tensor *gate = gated->src[0], *up = upped != nullptr ? upped->src[0] : nullptr, *x = gated->src[1];
        const std::int64_t rows = ids->ne[1], routes = ids->ne[0], experts = stack->ne[2], inner = stack->ne[0], hidden = stack->ne[1];
        if (up == nullptr)
        {
            if (gate->ne[1] != 2 * inner) return false;
            up = ggml_view_3d(g->ctx, gate, gate->ne[0], inner, experts, gate->nb[1], gate->nb[2], static_cast<std::size_t>(inner) * gate->nb[1]);
            gate = ggml_view_3d(g->ctx, gate, gate->ne[0], inner, experts, gate->nb[1], gate->nb[2], 0);
        }
        const auto reads = [&](const ggml_tensor* w, tsg::MetalExperts as) { return resident_weight(g, w) && w->ne[3] == 1 && tsg::metal_prompt_experts_reads(w, as); };
        if (gate->type != up->type || !ggml_are_same_shape(gate, up) || gate->ne[0] != hidden || gate->ne[1] != inner || gate->ne[2] != experts || gate->nb[2] != up->nb[2]) return false;
        const bool int8 = many && squared && g->prompt_int8 && tsg::metal_step_available(graph_backend(g), tsg::METAL_STEP_PROMPT_INT8) && tsg::metal_int8_available(graph_backend(g))
            && tsg::metal_int8_experts_takes(up, stack, rows, routes);
        few = few && !int8 && resident_weight(g, gate) && resident_weight(g, stack) && gate->ne[3] == 1 && stack->ne[3] == 1 && tsg::metal_few_experts_read(gate, stack);
        if (!few
            && (!many || hidden % 64 != 0 || inner < kPromptExpertsInputs || (squared && inner % 64 != 0) || experts > 1024 || rows * routes > INT32_MAX
                || !reads(gate, squared ? tsg::MetalExperts::Squared : tsg::MetalExperts::Gated) || (!squared && !reads(up, tsg::MetalExperts::Gated))
                || !reads(stack, tsg::MetalExperts::Down)))
            return false;
        if (x->type != GGML_TYPE_F32 || x->ne[0] != hidden || x->ne[1] != 1 || x->ne[2] != rows || x->ne[3] != 1 || ids->type != GGML_TYPE_I32
            || ids->ne[2] != 1 || ids->ne[3] != 1 || ids->nb[0] != sizeof(std::int32_t) || weights->type != GGML_TYPE_F32
            || ggml_nelements(weights) != routes * rows)
            return false;
        if (!ggml_is_contiguous(x)) x = ggml_cont(g->ctx, x);
        if (!ggml_is_contiguous(weights)) weights = ggml_cont(g->ctx, weights);
        if (few)
        {
            ggml_tensor* node = owned_node(g, TSG_METAL_FEW_EXPERTS, hidden, rows + tsg::metal_few_experts_rows(hidden, inner, rows, routes), 1, 1, { x, ids, weights, gate, stack }, 0,
                                           "a step's routed experts");
            g->owned_descs.back().f0 = limit;
            g->few_experts_rows = std::max(g->few_experts_rows, rows);
            results = { ggml_view_2d(g->ctx, node, hidden, rows, node->nb[1], 0) };
            return true;
        }
        if (!int8)
            if (ggml_tensor* halves = half_rows_beside(g, x); halves != nullptr) x = halves;
        ggml_tensor* node = owned_node(g, TSG_GRAPH_PROMPT_EXPERTS, hidden, rows + (int8 ? tsg::metal_int8_experts_rows(hidden, inner, rows, routes, experts)
                                                                                         : tsg::metal_prompt_experts_rows(hidden, inner, rows, routes, experts, 0)),
                                       1, 1, { x, ids, weights, gate, up, stack }, activation, int8 ? "a prompt step's routed experts in INT8" : "a prompt step's routed experts");
        g->owned_descs.back().f0 = limit;
        g->owned_descs.back().i2 = int8 ? 1 : 0;
        results = { ggml_view_2d(g->ctx, node, hidden, rows, node->nb[1], 0) };
        return true;
#else
        (void) g; (void) s; (void) results;
        return false;
#endif
    }

    // GraphFusion.SharedExpertGate behind such a node, over the same rows: a second node with the dense Q8_0 shared expert in its
    // passes, routed + sigmoid(x . w) * down(silu(gate x) * (up x)); the first then has no reader and stays out of the graph, as the
    // shared expert's own products do. False, and the region's own ops: a shared expert that is not two products of those rows and
    // their SwiGLU, or matrices the kernels do not take.
    bool try_lower_prompt_shared_expert(TsgGraph* g, int kind, const int* s, int ns, std::vector<ggml_tensor*>& results)
    {
        if (kind != FUSED_SHARED_EXPERT_GATE || ns != 4 || g_backend_type != BACKEND_TYPE_METAL) return false;
#if defined(TSG_GGML_USE_METAL)
        ggml_tensor *output = node_at(g, s[0]), *shared = node_at(g, s[1]), *x = node_at(g, s[2]), *w = node_at(g, s[3]);
        ggml_tensor* routed = output->view_src;
        if (routed == nullptr || owned_kind(routed) != TSG_GRAPH_PROMPT_EXPERTS || output->view_offs != 0) return false;
        const tsg_dsv4_fused_desc d = *owned_desc(routed);
        // The matrix and the rows of a wide dense product with nothing behind it (dense_rows): halves, or INT8 where the program asks for it, which its products
        // give up here: in the node's passes, beside the routed experts', they take no longer.
        const auto product_of = [&](const ggml_tensor* t) {
            const bool wide = owned_kind(t) == TSG_GRAPH_DENSE_ROWS ? t->src[1]->type == GGML_TYPE_F16 && owned_desc(t)->i1 == 0 && owned_desc(t)->i2 == 0
                                                                    : owned_kind(t) == TSG_METAL_INT8_DENSE && t->type == GGML_TYPE_F32;
            return wide ? std::make_pair(t->src[0], t->src[1]) : std::make_pair<ggml_tensor*, ggml_tensor*>(nullptr, nullptr);
        };
        const auto [down, squeezed] = product_of(shared);
        if (d.i1 != 0 || down == nullptr || !(owned_kind(squeezed) == TSG_METAL_INT8_ROWS || (owned_kind(squeezed) == TSG_GRAPH_HALF_ROWS && owned_desc(squeezed)->i0 == 0))) return false;
        const ggml_tensor* act = squeezed->src[0];
        if (act->op != GGML_OP_GLU || ggml_get_glu_op(act) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(act, 1) != 0 || act->src[1] == nullptr) return false;
        const auto [gate, taken] = product_of(act->src[0]);
        const auto [up, same] = product_of(act->src[1]);
        if (gate == nullptr || up == nullptr || taken != same) return false;
        const auto made_of_x = [&](const auto& made) { const auto known = made.find(x); return known != made.end() && known->second == taken; };
        if (!made_of_x(g->half_rows) && !made_of_x(g->int8_rows)) return false;
        ggml_tensor* rows = half_rows_of(g, x);
        // The routed experts read these rows: as the same halves, or the floats that they were made of.
        const auto base_of = [](const ggml_tensor* t) { while (t->view_src != nullptr && t->view_offs == 0) t = t->view_src; return t; };
        if (routed->src[0] != rows && (routed->src[0]->type != GGML_TYPE_F32 || ggml_nelements(routed->src[0]) != ggml_nelements(x) || base_of(routed->src[0]) != base_of(x))) return false;
        const std::int64_t hidden = gate->ne[0], inner = gate->ne[1];
        if (!tsg::metal_prompt_experts_shares(gate->type, hidden, inner) || up->type != gate->type || down->type != gate->type || !ggml_are_same_shape(gate, up) || down->ne[0] != inner
            || down->ne[1] != hidden || hidden != routed->ne[0] || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || ggml_nelements(w) != hidden || !resident_weight(g, w))
            return false;
        const ggml_tensor *ids = routed->src[1], *stack = routed->src[5];
        ggml_tensor* node = owned_node(g, TSG_GRAPH_PROMPT_EXPERTS, hidden, ids->ne[1] + tsg::metal_prompt_experts_rows(hidden, stack->ne[0], ids->ne[1], ids->ne[0], stack->ne[2], inner), 1, 1,
                                       { rows, routed->src[1], routed->src[2], routed->src[3], routed->src[4], routed->src[5], gate, up, down, w }, d.i0, "a prompt step's experts");
        g->owned_descs.back().i1 = 1;
        g->owned_descs.back().f0 = d.f0;
        results = { ggml_view_2d(g->ctx, node, hidden, ids->ne[1], node->nb[1], 0) };
        return true;
#else
        (void) g; (void) s; (void) results;
        return false;
#endif
    }

    // The expert layer of a step of few rows on ggml_metal as one node (TSG_GRAPH_STEP_MOE, tsg_metal_step.h). GraphFusion.RoutedExperts
    // becomes the routed part of it (the router's own product too, where its matrix is an F32 leaf); GraphFusion.SharedExpertGate
    // behind it, over the same rows, a second node with the shared expert in it, and the first then has no reader and stays out
    // of the graph. False, and the region's own ops: a router of another rule, another activation, stacks or rows the kernels do
    // not take, a shared expert that is not two dense products and their SwiGLU, or a device without the kernels.
    bool try_lower_step_experts(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip, int nfp, std::vector<ggml_tensor*>& results)
    {
        if ((kind != FUSED_ROUTED_EXPERTS && kind != FUSED_SHARED_EXPERT_GATE) || g_backend_type != BACKEND_TYPE_METAL) return false;
#if defined(TSG_GGML_USE_METAL)
        // Not in a graph whose run takes no nodes of TensorSharp's own (run selection: a rank's, a DiT's, platform convolutions).
        if (g->ranked || g->wide_token_products || g->dit_regions > 0 || g->fast_convs > 0 || tsg::bonsai_any_transform()) return false;
        const auto resident = [&](const ggml_tensor* w) {
            const ggml_tensor* base = w;
            while (base->view_src != nullptr) base = base->view_src;
            const Leaf* leaf = leaf_of(g, base);
            return leaf != nullptr && leaf->role == LEAF_WEIGHT && !leaf->host_only;
        };
        const auto rows_of = [](const ggml_tensor* x) {   // F32 rows, `nb[1]` apart
            return x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) && x->nb[1] % sizeof(float) == 0 && x->ne[2] == 1 && x->ne[3] == 1;
        };
        // The matrix of a dense product of the rows x at ggml's own precisions; null for anything else.
        const auto matrix_of = [&](const ggml_tensor* t, const ggml_tensor* x, ggml_type type) -> ggml_tensor* {
            const bool own = owned_kind(t) == TSG_GRAPH_DENSE_ROWS;
            if (!own && (t->op != GGML_OP_MUL_MAT || ggml_get_op_params_i32(t, 1) != GGML_HINT_NONE || ggml_prec_get_acc(t) != GGML_PREC_UNDEFINED
                         || ggml_prec_get_src(t, 1) != GGML_PREC_UNDEFINED))
                return nullptr;
            ggml_tensor* w = t->src[0];
            return t->src[1] == x && w->type == type && w->ne[0] == x->ne[0] && w->ne[2] == 1 && w->ne[3] == 1
                && w->nb[1] == ggml_row_size(type, w->ne[0]) && resident(w) ? w : nullptr;
        };
        const auto shape_of = [](const ggml_tensor* gate, const ggml_tensor* down, std::int64_t rows, std::int64_t routes) {
            tsg::MetalStepMoe m;
            m.hidden = gate->ne[0]; m.inner = gate->ne[1]; m.experts = gate->ne[2]; m.rows = rows; m.routes = routes;
            m.gate_type = gate->type; m.down_type = down->type;
            m.gate_row_bytes = static_cast<std::int64_t>(gate->nb[1]); m.gate_expert_bytes = static_cast<std::int64_t>(gate->nb[2]);
            m.down_row_bytes = static_cast<std::int64_t>(down->nb[1]); m.down_expert_bytes = static_cast<std::int64_t>(down->nb[2]);
            return m;
        };
        const auto node_of = [&](const tsg::MetalStepMoe& m, std::initializer_list<ggml_tensor*> args, int flags, float least, float scale) {
            ggml_tensor* node = owned_node(g, TSG_GRAPH_STEP_MOE, m.hidden, m.rows + tsg::metal_step_moe_rows(m), 1, 1, args, static_cast<int>(m.rows), "a step's experts");
            tsg_dsv4_fused_desc& d = g->owned_descs.back();
            d.i1 = static_cast<int>(m.routes);
            d.i2 = flags;
            d.f0 = least;
            d.f1 = scale;
            results = { ggml_view_2d(g->ctx, node, m.hidden, m.rows, node->nb[1], 0) };
            return true;
        };

        if (kind == FUSED_ROUTED_EXPERTS)
        {
            if (ns != 5 || nip != 2 || nfp != 0) return false;   // a softmax router's most probable experts under a plain SwiGLU
            ggml_tensor *x = node_at(g, s[0]), *logits = node_at(g, s[1]), *gate = node_at(g, s[2]), *up = node_at(g, s[3]), *down = node_at(g, s[4]);
            if (!rows_of(x) || !rows_of(logits) || x->ne[0] != gate->ne[0] || logits->ne[0] != gate->ne[2] || logits->ne[1] != x->ne[1]
                || gate->type != up->type || !ggml_are_same_shape(gate, up) || !ggml_are_same_stride(gate, up) || gate->ne[3] != 1 || down->ne[3] != 1
                || down->ne[0] != gate->ne[1] || down->ne[1] != gate->ne[0] || down->ne[2] != gate->ne[2])
                return false;
            const tsg::MetalStepMoe m = shape_of(gate, down, x->ne[1], ip[0]);
            if (!tsg::metal_step_takes_moe(m) || !resident(gate) || !resident(up) || !resident(down)
                || !tsg::metal_step_available(graph_backend(g), tsg::METAL_STEP_MOE) || !tsg::metal_graph_ops_available(graph_backend(g)))
                return false;
            ggml_tensor* router = matrix_of(logits, x, GGML_TYPE_F32);
            return node_of(m, { x, router != nullptr ? router : logits, gate, up, down },
                           (router != nullptr ? tsg::METAL_STEP_MOE_ROUTER : 0) | (ip[1] != 0 ? tsg::METAL_STEP_MOE_NORMALIZE : 0), 6.103515625e-5f, 1.0f);
        }

        // moe + shared * sigmoid(x . w)
        if (ns != 4) return false;
        ggml_tensor *output = node_at(g, s[0]), *shared = node_at(g, s[1]), *x = node_at(g, s[2]), *w = node_at(g, s[3]);
        ggml_tensor* experts = output->view_src;
        if (experts == nullptr || owned_kind(experts) != TSG_GRAPH_STEP_MOE || output->view_offs != 0 || experts->src[0] != x) return false;
        const auto* d = static_cast<const tsg_dsv4_fused_desc*>(reinterpret_cast<const ggml_custom_op_params*>(experts->op_params)->userdata);
        ggml_tensor* act = shared->src[1];
        if ((d->i2 & tsg::METAL_STEP_MOE_SHARED) != 0 || act == nullptr || act->op != GGML_OP_GLU || ggml_get_glu_op(act) != GGML_GLU_OP_SWIGLU
            || ggml_get_op_params_i32(act, 1) != 0 || act->src[1] == nullptr || w->type != GGML_TYPE_F32 || w->ne[0] != x->ne[0] || ggml_nrows(w) != 1 || !resident(w))
            return false;
        ggml_tensor *down = matrix_of(shared, act, GGML_TYPE_Q8_0), *gate = matrix_of(act->src[0], x, GGML_TYPE_Q8_0), *up = matrix_of(act->src[1], x, GGML_TYPE_Q8_0);
        if (down == nullptr || gate == nullptr || up == nullptr || !ggml_are_same_shape(gate, up) || down->ne[0] != gate->ne[1] || down->ne[1] != x->ne[0]) return false;
        tsg::MetalStepMoe m = shape_of(experts->src[2], experts->src[4], d->i0, d->i1);
        m.shared_inner = gate->ne[1];
        if (!tsg::metal_step_takes_moe(m)) return false;
        const int flags = d->i2 | tsg::METAL_STEP_MOE_SHARED;
        const float least = d->f0, scale = d->f1;
        return node_of(m, { x, experts->src[1], experts->src[2], experts->src[3], experts->src[4], gate, up, down, w }, flags, least, scale);
#else
        (void) g; (void) s; (void) ns; (void) ip; (void) nip; (void) nfp; (void) results;
        return false;
#endif
    }

#if defined(TSG_GGML_USE_METAL)
    // The rows that a node which nothing has placed yet has.
    void set_rows(ggml_tensor* node, std::int64_t rows)
    {
        node->ne[1] = rows;
        node->nb[3] = node->nb[2] = node->nb[1] * static_cast<std::size_t>(rows);
    }

    tsg::MetalStepHc hc_write_shape(const tsg_dsv4_fused_desc& d) { return { d.i0, d.i1, 32, d.i5, d.i3 == 2, d.i4 }; }

    // The write whose streams these are, all of its rows, or null.
    ggml_tensor* hc_write_of(const ggml_tensor* streams, const tsg::MetalStepHc& h)
    {
        ggml_tensor* made = streams->view_src;
        return made != nullptr && owned_kind(made) == TSG_GRAPH_STEP_HC_WRITE && streams->view_offs == 0 && owned_desc(made)->i0 == h.hidden && owned_desc(made)->i1 == h.hc
            && owned_desc(made)->i5 == h.rows ? made : nullptr;
    }

    // That write of more than a few rows leaves its streams as halves from here on, for a write behind it or a read of this eps. False: a read of
    // another took them first.
    bool hc_leave_halves(ggml_tensor* write, const float* eps)
    {
        tsg_dsv4_fused_desc& d = *owned_desc(write);
        if (eps != nullptr)
        {
            if (d.i2 != 0 && d.f0 != *eps) return false;
            d.i2 = 1;
            d.f0 = *eps;
        }
        d.i4 |= tsg::METAL_STEP_HC_HALVES;
        set_rows(write, tsg::metal_step_hc_write_rows(hc_write_shape(d)));
        return true;
    }
#endif

    // GraphFusion.HcRead and HcScatter on ggml_metal as one node each (TSG_GRAPH_STEP_HC_READ, _WRITE,
    // tsg_metal_step.h); behind a write, a read takes the streams' squares that it left, or both take its halves. False, and the region's
    // own ops: other weights than the kernels take, other shapes, or a device without the kernels.
    bool try_lower_step_hc(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip, const float* fp, int nfp, std::vector<ggml_tensor*>& results)
    {
        if ((kind != FUSED_HC_READ && kind != FUSED_HC_SCATTER) || g_backend_type != BACKEND_TYPE_METAL || nip < 2) return false;
#if defined(TSG_GGML_USE_METAL)
        if (g->ranked || g->wide_token_products || g->dit_regions > 0 || g->fast_convs > 0 || tsg::bonsai_any_transform()) return false;
        const auto floats = [](const ggml_tensor* t, std::int64_t n) { return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == n; };
        tsg::MetalStepHc h;
        h.hidden = ip[0];
        h.hc = ip[1];
        h.rank = kind == FUSED_HC_READ && nip >= 3 ? ip[2] : 32;
        ggml_tensor* streams = node_at(g, s[0]);
        if (h.hidden <= 0 || h.hc <= 0) return false;
        const std::int64_t width = h.hidden * h.hc;
        h.rows = ggml_nelements(streams) / width;
        if (!tsg::metal_step_takes_hc(h) || !floats(streams, width * h.rows)) return false;
        const auto available = [&] { return tsg::metal_step_available(graph_backend(g), tsg::METAL_STEP_HC) && tsg::metal_graph_ops_available(graph_backend(g)); };
        if (kind == FUSED_HC_SCATTER)
        {
            if (ns < 3) return false;
            ggml_tensor *block = node_at(g, s[1]), *weights = node_at(g, s[2]);
            if (!floats(block, h.hidden * h.rows) || !floats(weights, h.hc * h.rows) || !available()) return false;
            ggml_tensor* before = tsg::metal_step_hc_in_halves(h) ? hc_write_of(streams, h) : nullptr;
            if (before != nullptr) hc_leave_halves(before, nullptr);
            ggml_tensor* node = owned_node(g, TSG_GRAPH_STEP_HC_WRITE, width, tsg::metal_step_hc_write_rows(h), 1, 1, { before != nullptr ? before : streams, block, weights },
                                           static_cast<int>(h.hidden), "a step's hyper-connection write");
            tsg_dsv4_fused_desc& d = g->owned_descs.back();
            d.i1 = static_cast<int>(h.hc);
            d.i3 = before != nullptr ? 2 : 0;
            d.i4 = tsg::METAL_STEP_HC_FLOATS;
            d.i5 = static_cast<int>(h.rows);
            results = { ggml_view_2d(g->ctx, node, width, h.rows, node->nb[1], 0) };
            return true;
        }
        if (ns != 5 || nip < 3 || nfp < 1) return false;
        ggml_tensor *gamma = node_at(g, s[1]), *down = node_at(g, s[2]), *inject = node_at(g, s[3]), *up = node_at(g, s[4]);
        const auto matrix = [&](const ggml_tensor* w, std::int64_t k, std::int64_t n) {
            const ggml_tensor* base = w;
            while (base->view_src != nullptr) base = base->view_src;
            const Leaf* leaf = leaf_of(g, base);
            return leaf != nullptr && leaf->role == LEAF_WEIGHT && !leaf->host_only && w->ne[0] == k && w->ne[1] == n && ggml_is_contiguous(w)
                && tsg::metal_step_takes_hc_weights(h, w->type, k, static_cast<std::int64_t>(w->nb[1]));
        };
        if (!floats(gamma, width) || !matrix(down, width, h.rank) || !matrix(inject, width, h.hc) || !matrix(up, h.rank, width) || !available()) return false;
        const float most = tsg::metal_step_hc_in_halves(h) ? hc_normed_most(g, gamma, h.hidden) : 0.0f;
        if (!(most <= 65504.0f)) return false;   // a half's largest
        ggml_tensor* write = hc_write_of(streams, h);
        h.given = write != nullptr && tsg::metal_step_hc_in_halves(h) && hc_leave_halves(write, &fp[0]);
        ggml_tensor* node = owned_node(g, TSG_GRAPH_STEP_HC_READ, h.hidden, h.rows + tsg::metal_step_hc_read_rows(h), 1, 1, { h.given ? write : streams, gamma, down, inject, up },
                                       static_cast<int>(h.hidden), "a step's hyper-connection read");
        tsg_dsv4_fused_desc& d = g->owned_descs.back();
        d.i1 = static_cast<int>(h.hc);
        d.i2 = static_cast<int>(h.rank);
        d.i3 = h.given ? 2 : write != nullptr && !tsg::metal_step_hc_in_halves(h) ? 1 : 0;
        d.i4 = tsg::METAL_STEP_HC_FLOATS;
        d.i5 = static_cast<int>(h.rows);
        d.f0 = fp[0];
        d.f1 = hc_mix_unit(most);
        results = { ggml_view_2d(g->ctx, node, h.hidden, h.rows, node->nb[1], 0),
                    ggml_view_2d(g->ctx, node, h.hc, h.rows, static_cast<std::size_t>(h.hc) * sizeof(float), tsg::metal_step_hc_weights_at(h)) };
        return true;
#else
        (void) g; (void) s; (void) ns; (void) ip; (void) fp; (void) nfp; (void) results;
        return false;
#endif
    }

    // GraphFusion.WideWrite and WideRead on ggml_metal and ggml_cuda (TSG_WIDE_RESIDUAL, tsg_wide_residual.h): a write is a node, and a read
    // of the streams that it leaves joins it; other reads are nodes of their own. False, and the region's own ops: other shapes, or a device
    // without the kernel.
    bool try_lower_wide(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip, const float* fp, int nfp, std::vector<ggml_tensor*>& results)
    {
        if ((kind != FUSED_WIDE_READ && kind != FUSED_WIDE_WRITE) || ns != 2 || nip < 2 || g->wide_token_products || g->dit_regions > 0 || g->fast_convs > 0)
            return false;
        const bool read = kind == FUSED_WIDE_READ;
        const std::int64_t n = ip[0], streams = ip[1], width = n * streams;
        if (!tsg::wide_residual_takes(n, streams) || nfp < (read ? streams + 1 : 2 * streams)) return false;
        ggml_tensor *x = node_at(g, s[0]), *with = node_at(g, s[1]);
        const std::int64_t rows = ggml_nelements(x) / width;
        const auto floats = [](const ggml_tensor* t, std::int64_t count) { return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == count; };
        if (rows < 1 || rows > INT32_MAX || !floats(x, width * rows) || !floats(with, read ? n : n * rows)) return false;
        std::size_t half_bytes = 0;
#if defined(TSG_GGML_USE_METAL)
        if (g_backend_type == BACKEND_TYPE_METAL)
        {
            if (g->ranked || !tsg::metal_wide_available(graph_backend(g)) || !tsg::metal_graph_ops_available(graph_backend(g))) return false;
            half_bytes = tsg::metal_wide_half_bytes(n, rows);
        }
        else
#endif
#if defined(TSG_GGML_USE_CUDA)
        if (g_backend_type == BACKEND_TYPE_CUDA)
        {
            if (!cuda_step_takes(CUDA_STEP_HC) || !f32_aligned(x) || !f32_aligned(with)) return false;
        }
        else
#endif
            return false;
        const auto sized = [&](const tsg_wide_residual& w) {
            const std::size_t row = static_cast<std::size_t>(width) * sizeof(float);
            return static_cast<std::int64_t>((w.bytes() + row - 1) / row);
        };
        const auto made_node = [&](std::int64_t height, const std::vector<ggml_tensor*>& from, tsg_wide_residual& w, const char* what) {
            ggml_tensor* node = owned_node(g, TSG_WIDE_RESIDUAL, width, height, 1, 1, from, 0, what);
            g->owned_descs.back().object = &w;
#if defined(TSG_GGML_USE_CUDA)
            g->owned_descs.back().cuda_compute = tsg::cuda_wide_run;
#endif
            return node;
        };
        const auto view = [&](ggml_tensor* node, const tsg_wide_residual& w) {
            return ggml_view_2d(g->ctx, node, n, rows, static_cast<std::size_t>(n) * sizeof(float), w.read_at(w.reads - 1));
        };
        if (read)
        {
            ggml_tensor* made = x->view_src;
            tsg_wide_residual* w = made != nullptr && owned_kind(made) == TSG_WIDE_RESIDUAL && x->view_offs == 0 ? static_cast<tsg_wide_residual*>(owned_desc(made)->object) : nullptr;
            const bool joins = w != nullptr && w->addends != 0 && w->n == n && w->rows == rows && w->reads < 2 && (w->reads == 0 || w->eps == fp[streams]);
            if (!joins)
            {
                w = &g->wide_residuals.emplace_back();
                w->n = n;
                w->rows = rows;
                w->half_bytes = half_bytes;
            }
            std::copy(fp, fp + streams, w->read[w->reads]);
            w->eps = fp[streams];
            w->floats |= 1u << w->reads;
            w->reads++;
            if (joins)
            {
                made->src[w->addends + w->reads] = with;
                made->ne[1] = sized(*w);
                made->nb[3] = made->nb[2] = made->nb[1] * static_cast<std::size_t>(made->ne[1]);
            }
            else
                made = made_node(sized(*w), { x, with }, *w, "a read of the residual streams");
            results = { view(made, *w) };
            return true;
        }
        tsg_wide_residual& w = g->wide_residuals.emplace_back();
        w.n = n;
        w.rows = rows;
        w.half_bytes = half_bytes;
        std::copy(fp, fp + streams, w.keep);
        std::copy(fp + streams, fp + 2 * streams, w.add);
        // An output that is a sum of two is added here.
        bool sum = with->op == GGML_OP_ADD && ggml_are_same_shape(with->src[0], with->src[1]) && floats(with->src[0], n * rows) && floats(with->src[1], n * rows);
#if defined(TSG_GGML_USE_CUDA)
        sum = sum && (g_backend_type != BACKEND_TYPE_CUDA || (f32_aligned(with->src[0]) && f32_aligned(with->src[1])));
#endif
        w.addends = sum ? 2 : 1;
        ggml_tensor* node = made_node(rows, sum ? std::vector<ggml_tensor*>{ x, with->src[0], with->src[1] } : std::vector<ggml_tensor*>{ x, with }, w,
                                      "a write of the residual streams");
        results = { ggml_view_2d(g->ctx, node, width, rows, node->nb[1], 0) };
        return true;
    }

    // GraphFusion.DFlashConv and DFlashSelectorWalk on ggml_metal as one node each (TSG_GRAPH_DRAFT_CONV, _WALK, tsg_metal_draft.h).
    // False, and the region's own ops: other shapes, or a device without the kernels.
    bool try_lower_draft(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip, std::vector<ggml_tensor*>& results)
    {
        if ((kind != FUSED_DFLASH_CONV && kind != FUSED_DFLASH_SELECTOR_WALK) || g_backend_type != BACKEND_TYPE_METAL || g->ranked) return false;
#if defined(TSG_GGML_USE_METAL)
        const auto floats = [](const ggml_tensor* t, std::int64_t n) { return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == n; };
        const auto available = [&] { return tsg::metal_draft_available(graph_backend(g)) && tsg::metal_graph_ops_available(graph_backend(g)); };
        if (kind == FUSED_DFLASH_CONV)
        {
            if (ns != 3 || nip < 5) return false;
            ggml_tensor *x = node_at(g, s[0]), *deltas = node_at(g, s[1]), *filter = node_at(g, s[2]);
            const std::int64_t taps = ip[0], group = ip[1], groups = ip[2], side = ip[3], stride = ip[4], hidden = group * groups;
            if (hidden <= 0 || !tsg::metal_draft_takes_conv(hidden, taps, group)) return false;
            const std::int64_t rows = ggml_nelements(x) / hidden, block = nip >= 6 ? ip[5] : rows;
            if (rows < 1 || block < 1 || rows % block != 0 || rows * hidden >= (std::int64_t(1) << 31) || (side != 0 && side != 1) || stride < 2 * taps * groups
                || !floats(x, hidden * rows) || !floats(deltas, stride * rows) || !floats(filter, 2 * taps * hidden) || !available())
                return false;
            ggml_tensor* node = owned_node(g, TSG_GRAPH_DRAFT_CONV, hidden, rows, 1, 1, { x, deltas, filter }, static_cast<int>(block), "a drafter's convolution");
            tsg_dsv4_fused_desc& d = g->owned_descs.back();
            d.i1 = static_cast<int>(taps);
            d.i2 = static_cast<int>(group);
            d.i3 = static_cast<int>(side);
            d.i4 = static_cast<int>(stride);
            results = { node };
            return true;
        }
        if (ns != 6 || nip != 4) return false;
        const std::int64_t k = ip[0], rank = ip[1], positions = ip[2], requests = ip[3], rows = positions * requests;
        if (positions < 1 || positions > 64 || requests < 1 || requests > 4096 || !tsg::metal_draft_takes_walk(k, rank)) return false;
        ggml_tensor* in[6];
        for (int i = 0; i < 6; i++) in[i] = node_at(g, s[i]);
        if (!floats(in[0], k * rows) || !floats(in[1], k * rows) || !floats(in[2], rank * k * rows) || (positions > 1 && !floats(in[3], rank * k * rows))
            || !floats(in[4], rank * rows) || !floats(in[5], rank * requests) || !available())
            return false;
        ggml_tensor* node = owned_node(g, TSG_GRAPH_DRAFT_WALK, requests, 2 * positions, 1, 1, { in[0], in[1], in[2], in[3], in[4], in[5] }, static_cast<int>(k),
                                       "a drafter's walk through its candidates");
        tsg_dsv4_fused_desc& d = g->owned_descs.back();
        d.i1 = static_cast<int>(rank);
        d.i2 = static_cast<int>(positions);
        d.i3 = static_cast<int>(requests);
        for (std::int64_t i = 0; i < 2 * positions; i++) results.push_back(ggml_view_1d(g->ctx, node, requests, static_cast<std::size_t>(i) * node->nb[1]));
        return true;
#else
        (void) g; (void) s; (void) ns; (void) ip; (void) nip; (void) results;
        return false;
#endif
    }

    // A product of GraphProgram.TokenInt8Activations: of a whole weight leaf that is an INT4 matrix in groups of 256 (Q4_K blocks
    // of one scale and one offset), read as its packed device copy, on a backend with kernels for it. Null: the backend's own
    // product.
    ggml_tensor* int4_product(TsgGraph* g, ggml_tensor* w, ggml_tensor* x)
    {
        if (w->type != GGML_TYPE_Q4_K || w->ne[2] != 1 || w->ne[3] != 1 || w->view_src != nullptr || x->type != GGML_TYPE_F32
            || x->ne[0] != w->ne[0] || x->nb[0] != sizeof(float) || tsg::bonsai_any_transform() || !tsg::int4_groups_available(graph_backend(g)))
            return nullptr;
        Leaf* leaf = leaf_of(g, w);
        if (leaf == nullptr || leaf->role != LEAF_WEIGHT || leaf->data == nullptr || leaf->host_only) return nullptr;
        const std::int64_t rows = ggml_nrows(x);
        // The kernels index in int32.
        if (rows * std::max(w->ne[0], w->ne[1]) >= (std::int64_t(1) << 31)) return nullptr;
        std::shared_ptr<const tsg::Int4Groups> packed;
        {
            ScopedRank scope(g->rank);   // a layer split's stages are recorded from one thread
            packed = tsg::int4_groups_of(graph_backend(g), leaf->data, w->ne[0], w->ne[1]);
        }
        if (packed == nullptr) return nullptr;
        ggml_tensor* tokens = x;
        if (x->ne[2] != 1 || x->ne[3] != 1)
            tokens = ggml_reshape_2d(g->ctx, ggml_is_contiguous(x) ? x : ggml_cont(g->ctx, x), x->ne[0], rows);
#if defined(TSG_GGML_USE_CUDA)
        if (g_backend_type == BACKEND_TYPE_CUDA)
        {
            // The tokens' codes, once for all their products. The kernel reads rows of four floats at a time.
            ggml_tensor*& codes = g->int8_tokens[x];
            if (codes == nullptr)
            {
                if (tokens->nb[1] % 16 != 0 || (tokens->view_src != nullptr && tokens->view_offs % 16 != 0)) tokens = ggml_cont(g->ctx, tokens);
                codes = owned_node(g, TSG_GRAPH_INT8_TOKENS, tsg::cuda_int8_tokens_bytes(w->ne[0], rows), 1, 1, 1, { tokens }, 0,
                                   "an INT4 product's tokens", GGML_TYPE_I8);
            }
            tokens = codes;
        }
#endif
        ggml_tensor* up = nullptr;
#if defined(TSG_GGML_USE_METAL)
        // A SwiGLU on ggml_metal, of two tensors or of one's halves: the pass that rounds the tokens computes it.
        if (g_backend_type == BACKEND_TYPE_METAL && tokens == x && x->op == GGML_OP_GLU && ggml_get_glu_op(x) == GGML_GLU_OP_SWIGLU
            && x->src[0]->type == GGML_TYPE_F32 && x->src[0]->nb[0] == sizeof(float)
            && (x->src[1] == nullptr || (x->src[1]->type == GGML_TYPE_F32 && x->src[1]->nb[0] == sizeof(float))))
        {
            ggml_tensor* gate = x->src[0];
            const auto half = [&](int i) {
                return ggml_view_2d(g->ctx, gate, x->ne[0], rows, gate->nb[1], static_cast<std::size_t>(i * x->ne[0]) * sizeof(float));
            };
            const int swapped = ggml_get_op_params_i32(x, 1);
            tokens = x->src[1] != nullptr ? gate : half(swapped);
            up = x->src[1] != nullptr ? x->src[1] : half(1 - swapped);
        }
#endif
        ggml_tensor* out = owned_node(g, TSG_GRAPH_INT4_PRODUCT, w->ne[1], rows, 1, 1, { tokens, up }, 0, "an INT4 product");
        g->owned_descs.back().object = const_cast<tsg::Int4Groups*>(packed.get());
        g->int4_weights.push_back(std::move(packed));
        leaf->packed = true;
        g->widest_product_rows = std::max(g->widest_product_rows, rows);
        return x->ne[2] == 1 && x->ne[3] == 1 ? out : ggml_reshape_4d(g->ctx, out, w->ne[1], x->ne[1], x->ne[2], x->ne[3]);
    }

#if defined(TSG_GGML_USE_METAL)
    // The largest value that the normed streams of a hyper-connection read can have: sqrt(n), times the largest gamma. Infinite where the
    // gammas are not at hand.
    float hc_normed_most(TsgGraph* g, const ggml_tensor* gamma, std::int64_t hidden)
    {
        const ggml_tensor* base = gamma;
        while (base->view_src != nullptr) base = base->view_src;
        const Leaf* leaf = leaf_of(g, base);
        if (leaf == nullptr || leaf->role != LEAF_WEIGHT || leaf->host_only || leaf->data == nullptr) return INFINITY;
        const float* values = reinterpret_cast<const float*>(static_cast<const std::uint8_t*>(leaf->data) + (gamma == base ? 0 : gamma->view_offs));
        float most = 0.0f;
        for (std::int64_t i = 0; i < ggml_nelements(gamma); i++) most = std::max(most, std::fabs(values[i]));
        return most * std::sqrt(static_cast<float>(hidden));
    }

    // The power of two over which the read's mix, means of those streams by a gate below one, fits a half's range: the rule of a row's
    // largest value (tsg_rows_shift) over the largest it can have.
    float hc_mix_unit(float most)
    {
        return (most >= 0.0625f && most <= 32768.0f) || most < 1e-30f ? 1.0f : std::ldexp(1.0f, std::ilogb(most) - 14);
    }

    // The dense product of many rows (TSG_GRAPH_DENSE_ROWS over half rows) whose F32 rows t is, in whatever shape. Null: something else's.
    ggml_tensor* rows_product_of(const ggml_tensor* t)
    {
        ggml_tensor* p = t->view_src != nullptr ? t->view_src : const_cast<ggml_tensor*>(t);
        return owned_kind(p) == TSG_GRAPH_DENSE_ROWS && p->type == GGML_TYPE_F32 && p->src[1]->type == GGML_TYPE_F16 && t->type == GGML_TYPE_F32 && t->view_offs == 0
            && ggml_is_contiguous(t) && t->ne[0] == p->ne[0] && ggml_nelements(t) == ggml_nelements(p) ? p : nullptr;
    }

    // That product with `more` (tsg::MetalStepRows) after it, which reads `with`; `halves`: as the half rows of the next product; limit: of
    // METAL_STEP_ROWS_SQUARED. The node it takes the place of is computed only where something else reads it.
    ggml_tensor* rows_product_then(TsgGraph* g, ggml_tensor* p, int more, ggml_tensor* with, bool halves, float limit = 0.0f)
    {
        const int then = owned_desc(p)->i1 | more;
        const std::int64_t N = p->ne[0], rows = p->ne[1];
        std::vector<ggml_tensor*> from;
        for (int i = 0; i < GGML_MAX_SRC && p->src[i] != nullptr; i++) from.push_back(p->src[i]);
        if (with != nullptr) from.push_back(with);
        ggml_tensor* node = owned_node(g, TSG_GRAPH_DENSE_ROWS, N, halves ? tsg::metal_step_half_rows(N, rows) : rows, 1, 1, from, 0, "a dense product and what follows it",
                                       halves ? GGML_TYPE_F16 : GGML_TYPE_F32);
        g->owned_descs.back().i1 = then;
        g->owned_descs.back().i2 = halves ? static_cast<int>(rows) : 0;
        g->owned_descs.back().f0 = limit;
        return node;
    }

    // a + b, one the rows of such a product: its bias, then a residual, added before the kernel writes the rows. A pass over them each
    // otherwise: with the GELU and the norms below, 43 of the 149 ms that Qwen4's picture tower took for 2,304 patches on an M5 Pro.
    ggml_tensor* fold_rows_add(TsgGraph* g, ggml_tensor* a, ggml_tensor* b)
    {
        if (g_backend_type != BACKEND_TYPE_METAL) return nullptr;
        for (int side = 0; side < 2; side++)
        {
            ggml_tensor *rows = side == 0 ? a : b, *other = side == 0 ? b : a, *p = rows_product_of(rows);
            if (p == nullptr || p->ne[0] % 4 != 0 || other->type != GGML_TYPE_F32 || !ggml_is_contiguous(other)) continue;
            const int then = owned_desc(p)->i1;
            if ((then & ~tsg::METAL_STEP_ROWS_BIAS) != 0) continue;
            const bool bias = side == 0 && then == 0 && other->ne[0] == p->ne[0] && ggml_nelements(other) == p->ne[0];
            if (!bias && !ggml_are_same_shape(rows, other)) continue;
            ggml_tensor* out = rows_product_then(g, p, bias ? tsg::METAL_STEP_ROWS_BIAS : tsg::METAL_STEP_ROWS_RESIDUAL, other, false);
            return ggml_are_same_shape(out, rows) ? out : ggml_reshape_4d(g->ctx, out, rows->ne[0], rows->ne[1], rows->ne[2], rows->ne[3]);
        }
        return nullptr;
    }

    // ggml's tanh GELU of such a product's rows; a product of these rows then takes them as the halves this one writes (half_rows_beside).
    ggml_tensor* fold_rows_gelu(TsgGraph* g, ggml_tensor* a)
    {
        ggml_tensor* p = g_backend_type == BACKEND_TYPE_METAL ? rows_product_of(a) : nullptr;
        if (p == nullptr || p->ne[0] % 4 != 0 || (owned_desc(p)->i1 & tsg::METAL_STEP_ROWS_GELU) != 0) return nullptr;
        ggml_tensor* out = rows_product_then(g, p, tsg::METAL_STEP_ROWS_GELU, nullptr, false);
        return ggml_are_same_shape(out, a) ? out : ggml_reshape_4d(g->ctx, out, a->ne[0], a->ne[1], a->ne[2], a->ne[3]);
    }

    // The half rows of x = norm(y) gamma [+ beta] from y, a layer norm or an RMS norm: one pass in place of the norm's and of the rounding.
    ggml_tensor* normed_half_rows(TsgGraph* g, ggml_tensor* x)
    {
        const std::int64_t K = x->ne[0], rows = ggml_nelements(x) / K;
        const auto row_of = [&](const ggml_tensor* t) { return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[0] == K && ggml_nelements(t) == K; };
        ggml_tensor *scaled = x, *beta = nullptr;
        if (x->op == GGML_OP_ADD && row_of(x->src[1])) { scaled = x->src[0]; beta = x->src[1]; }
        if (scaled->op != GGML_OP_MUL || !row_of(scaled->src[1])) return nullptr;
        ggml_tensor* normed = scaled->src[0];
        if (normed->op != GGML_OP_NORM && normed->op != GGML_OP_RMS_NORM) return nullptr;
        ggml_tensor* y = normed->src[0];
        if (y->type != GGML_TYPE_F32 || !ggml_is_contiguous(y) || !ggml_are_same_shape(y, x)) return nullptr;
        ggml_tensor* flat = y->ne[2] == 1 && y->ne[3] == 1 ? y : ggml_reshape_2d(g->ctx, y, K, rows);
        ggml_tensor* halves = owned_node(g, TSG_GRAPH_HALF_ROWS, K, tsg::metal_step_half_rows(K, rows), 1, 1, { flat, scaled->src[1], beta }, normed->op == GGML_OP_NORM ? 1 : 2,
                                         "the normed rows of dense products", GGML_TYPE_F16);
        std::memcpy(&g->owned_descs.back().f0, normed->op_params, sizeof(float));
        return halves;
    }

    // A read of the streams as half rows, where x is all of its rows: the node keeps them beside the floats, or instead (drop_unread_wide_rows).
    ggml_tensor* wide_half_rows(TsgGraph* g, ggml_tensor* made, const ggml_tensor* x)
    {
        tsg_wide_residual& w = *static_cast<tsg_wide_residual*>(owned_desc(made)->object);
        for (int i = 0; w.half_bytes != 0 && i < w.reads; i++)
        {
            if (x->view_offs != w.read_at(i) || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[0] != w.n || ggml_nelements(x) != w.n * w.rows) continue;
            if (w.most[i] < 0.0f) w.most[i] = hc_normed_most(g, made->src[w.addends + i + 1], w.n);
            if (w.most[i] > 32768.0f) return nullptr;
            w.halves |= 1u << i;
            ggml_tensor* halves = ggml_view_2d(g->ctx, made, w.n, 1, static_cast<std::size_t>(w.n) * sizeof(float), w.halves_at(i));
            halves->type = GGML_TYPE_F16;
            halves->ne[1] = tsg::metal_step_half_rows(w.n, w.rows);
            halves->nb[0] = sizeof(std::uint16_t);
            halves->nb[1] = static_cast<std::size_t>(w.n) * sizeof(std::uint16_t);
            halves->nb[3] = halves->nb[2] = halves->nb[1] * static_cast<std::size_t>(halves->ne[1]);
            return halves;
        }
        return nullptr;
    }

    // The F32 rows x as half rows (TSG_GRAPH_HALF_ROWS) that the node of x writes beside them, or in their place where nothing reads
    // the floats: the mix of a hyper-connection read of many rows, the outputs of a prompt's delta-net layer, a product and its GELU or bounded square.
    // Null: another node's rows.
    ggml_tensor* half_rows_beside(TsgGraph* g, const ggml_tensor* x)
    {
        if (ggml_tensor* p = rows_product_of(x); p != nullptr)
            return (owned_desc(p)->i1 & tsg::METAL_STEP_ROWS_GELU) != 0 && p->ne[0] % 16 == 0 ? rows_product_then(g, p, 0, nullptr, true) : nullptr;
        float limit = 0.0f;
        if (const ggml_tensor* up = clamped_squared_relu_of(x, limit); up != nullptr)
        {
            ggml_tensor* p = rows_product_of(up);
            return p != nullptr && owned_desc(p)->i1 == 0 && p->ne[0] % 16 == 0 && limit < 0x1p50f ? rows_product_then(g, p, tsg::METAL_STEP_ROWS_SQUARED, nullptr, true, limit) : nullptr;
        }
        ggml_tensor* made = x->view_src;
        if (ggml_tensor* halves = made != nullptr && owned_kind(made) == TSG_WIDE_RESIDUAL ? wide_half_rows(g, made, x) : nullptr; halves != nullptr) return halves;
        if (made == nullptr || x->view_offs != 0 || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[0] != made->ne[0]) return nullptr;
        const std::int64_t rows = ggml_nelements(x) / x->ne[0];
        if (owned_kind(made) == TSG_GRAPH_GDN_OUTPUTS && rows == made->ne[1] && owned_desc(made)->i2 == 0)
        {
            const tsg_dsv4_fused_desc d = *owned_desc(made);
            ggml_tensor* halves = owned_node(g, TSG_GRAPH_GDN_OUTPUTS, x->ne[0], tsg::metal_step_half_rows(x->ne[0], rows), 1, 1, { made->src[0], made->src[1], made->src[2] }, d.i0,
                                             "a prompt's delta-net outputs", GGML_TYPE_F16);
            g->owned_descs.back().i1 = d.i1;
            g->owned_descs.back().f0 = d.f0;
            return halves;
        }
        if (owned_kind(made) != TSG_GRAPH_STEP_HC_READ) return nullptr;
        tsg_dsv4_fused_desc& d = *owned_desc(made);
        const tsg::MetalStepHc h{ d.i0, d.i1, d.i2, d.i5, d.i3 == 2, d.i4 | tsg::METAL_STEP_HC_HALVES };
        if (rows != h.rows || !tsg::metal_step_hc_in_halves(h)) return nullptr;   // (a request's rows of a step's)
        ggml_tensor*& halves = g->half_rows[made];
        if (halves != nullptr) return halves;
        d.i4 = h.leaves;
        set_rows(made, h.rows + tsg::metal_step_hc_read_rows(h));
        halves = ggml_view_2d(g->ctx, made, h.hidden, 1, made->nb[1], tsg::metal_step_hc_halves_at(h));
        halves->type = GGML_TYPE_F16;
        halves->ne[1] = tsg::metal_step_half_rows(h.hidden, h.rows);
        halves->nb[0] = sizeof(std::uint16_t);
        halves->nb[1] = static_cast<std::size_t>(h.hidden) * sizeof(std::uint16_t);
        halves->nb[3] = halves->nb[2] = halves->nb[1] * static_cast<std::size_t>(halves->ne[1]);
        return halves;
    }

    // Rows [K, ...] as the rows of a matrix.
    ggml_tensor* matrix_rows(TsgGraph* g, ggml_tensor* x)
    {
        return x->ne[2] == 1 && x->ne[3] == 1 ? x : ggml_reshape_2d(g->ctx, ggml_is_contiguous(x) ? x : ggml_cont(g->ctx, x), x->ne[0], ggml_nelements(x) / x->ne[0]);
    }

    // The F32 rows x as half rows, one node for every product that takes them: another node's, or a pass of their own.
    ggml_tensor* half_rows_of(TsgGraph* g, ggml_tensor* x)
    {
        ggml_tensor*& halves = g->half_rows[x];
        if (halves == nullptr) halves = half_rows_beside(g, x);
        if (halves == nullptr) halves = normed_half_rows(g, x);
        if (halves == nullptr)
            halves = owned_node(g, TSG_GRAPH_HALF_ROWS, x->ne[0], tsg::metal_step_half_rows(x->ne[0], ggml_nelements(x) / x->ne[0]), 1, 1, { matrix_rows(g, x) }, 0,
                                "the rows of dense products", GGML_TYPE_F16);
        return halves;
    }
#endif

#if defined(TSG_GGML_USE_METAL)
    // The largest magnitude that the F32 rows x can have by what made them: a normed read of the residual streams, RMS-normed rows times a weight, or a
    // clamped squared ReLU. Infinite where nothing of the kind did.
    float rows_most(TsgGraph* g, const ggml_tensor* x)
    {
        for (; x->op == GGML_OP_RESHAPE || x->op == GGML_OP_VIEW || x->op == GGML_OP_CONT; x = x->src[0])
        {
            if (x->src[0]->type != GGML_TYPE_F32) return INFINITY;
            const ggml_tensor* made = x->view_src;
            if (made != nullptr && owned_kind(made) == TSG_DELTA_PRODUCT) return hc_normed_most(g, made->src[9], tsg::kDeltaProductValues);   // its heads, normed
            if (made != nullptr && owned_kind(made) == TSG_METAL_FEW_EXPERTS) return made->src[5] != nullptr ? hc_normed_most(g, made->src[5], made->ne[0]) : INFINITY;
            if (made == nullptr || owned_kind(made) != TSG_WIDE_RESIDUAL) continue;
            const tsg_wide_residual& w = *static_cast<const tsg_wide_residual*>(owned_desc(made)->object);
            for (int i = 0; i < w.reads; i++)
                if (x->view_offs >= w.read_at(i) && x->view_offs + ggml_nbytes(x) <= w.read_at(i) + w.row_bytes())
                    return hc_normed_most(g, made->src[w.addends + 1 + i], w.n);
            return INFINITY;
        }
        if (x->op == GGML_OP_MUL && x->src[0]->op == GGML_OP_RMS_NORM && x->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(x->src[1]) && x->src[1]->ne[0] == x->ne[0]
            && ggml_nelements(x->src[1]) == x->ne[0])
            return hc_normed_most(g, x->src[1], x->ne[0]);
        float limit = 0.0f;
        return clamped_squared_relu_of(x, limit) != nullptr ? limit * limit : INFINITY;
    }
#endif

#if defined(TSG_GGML_USE_METAL)
    // The product of a prompt's F32 rows x [K, rows] and a matrix [K, N] of the device's in INT8 (tsg_metal_int8_rows.h), or null: too few rows, another format
    // or no such kernels here. Rows that a feed-forward's bounded square made of such a product come rounded from that product's own kernel. A matrix is
    // unpacked once where the rows are enough to pay for it.
    ggml_tensor* int8_product(TsgGraph* g, ggml_tensor* w, ggml_tensor* x)
    {
        const std::int64_t rows = x->ne[1];
        if (rows < tsg::kMetalInt8Rows || !tsg::metal_int8_available(graph_backend(g)) || !tsg::metal_int8_takes(w, rows, false)) return nullptr;
        ggml_tensor*& in = g->int8_rows[x];
        if (in == nullptr)
        {
            float limit = 0.0f;
            const ggml_tensor* up = clamped_squared_relu_of(x, limit);
            const bool squared = up != nullptr && owned_kind(up) == TSG_METAL_INT8_DENSE && ggml_nelements(up) == ggml_nelements(x) && tsg::metal_int8_takes(up->src[0], rows, true);
            in = squared ? owned_node(g, TSG_METAL_INT8_DENSE, tsg::metal_int8_bytes(x->ne[0], rows), 1, 1, 1, { up->src[0], up->src[1], up->src[2] }, static_cast<int>(rows), "a dense product and its square", GGML_TYPE_I8)
                         : owned_node(g, TSG_METAL_INT8_ROWS, tsg::metal_int8_bytes(x->ne[0], rows), 1, 1, 1, { x }, static_cast<int>(rows), "rows in INT8", GGML_TYPE_I8);
            if (squared) g->owned_descs.back().f0 = limit;
        }
        ggml_tensor* planes = nullptr;
        if (tsg::metal_int8_unpacks(w, rows))
        {
            ggml_tensor*& made = g->int8_planes[w];
            if (made == nullptr) made = owned_node(g, TSG_METAL_INT8_PLANES, tsg::metal_int8_planes_bytes(w), 1, 1, 1, { w }, 0, "a matrix unpacked for INT8", GGML_TYPE_I8);
            planes = made;
        }
        return owned_node(g, TSG_METAL_INT8_DENSE, w->ne[1], rows, 1, 1, { w, in, planes }, static_cast<int>(rows), "a dense product in INT8");
    }
#endif

#if defined(TSG_GGML_USE_METAL)
    // The rows relu(limit tanh(u / limit))^2 of a few-row product u, written by that product's kernel in place of u; x where they are anything else.
    ggml_tensor* few_rows_squared(TsgGraph* g, ggml_tensor* x)
    {
        float limit = 0.0f;
        const ggml_tensor* up = clamped_squared_relu_of(x, limit);
        if (up == nullptr || owned_kind(up) != TSG_METAL_FEW_DENSE || ggml_nelements(up) != ggml_nelements(x)) return x;
        ggml_tensor*& squared = g->squared_rows[x];
        if (squared == nullptr)
        {
            const float unit = owned_desc(up)->f0;
            squared = owned_node(g, TSG_METAL_FEW_DENSE, up->ne[0], up->ne[1], 1, 1, { up->src[0], up->src[1] }, 0, "a dense product and its square");
            g->owned_descs.back().f0 = unit;
            g->owned_descs.back().f1 = limit;
        }
        return squared;
    }
#endif

#if defined(TSG_GGML_USE_METAL)
    // The rows rms_norm(e) gain of a step's routed experts e, written by the last pass of their node in place of e; x where they are anything else.
    ggml_tensor* few_experts_normed(TsgGraph* g, ggml_tensor* x)
    {
        if (x->op != GGML_OP_MUL || x->src[0]->op != GGML_OP_RMS_NORM || x->ne[2] != 1 || x->ne[3] != 1) return x;
        const ggml_tensor *norm = x->src[0], *e = norm->src[0], *node = e->view_src;
        ggml_tensor* gain = x->src[1];
        if (owned_kind(node) != TSG_METAL_FEW_EXPERTS || node->src[5] != nullptr || e->view_offs != 0 || e->type != GGML_TYPE_F32 || !ggml_is_contiguous(e) || !ggml_are_same_shape(e, x)
            || gain->type != GGML_TYPE_F32 || !ggml_is_contiguous(gain) || ggml_nelements(gain) != x->ne[0] || x->ne[0] != node->ne[0])
            return x;
        ggml_tensor*& normed = g->squared_rows[x];
        if (normed == nullptr)
        {
            const float limit = owned_desc(node)->f0;
            ggml_tensor* n = owned_node(g, TSG_METAL_FEW_EXPERTS, node->ne[0], node->ne[1], 1, 1, { node->src[0], node->src[1], node->src[2], node->src[3], node->src[4], gain }, 0,
                                        "a step's routed experts, normed");
            g->owned_descs.back().f0 = limit;
            g->owned_descs.back().f1 = ggml_get_op_params_f32(norm, 0);
            normed = ggml_view_2d(g->ctx, n, x->ne[0], x->ne[1], n->nb[1], 0);
        }
        return normed;
    }
#endif

    // A product of F32 rows [K, ...] and a bound matrix [K, N] on ggml_metal, as TensorSharp's kernel: a few rows of a Q8_0 one (a decode step, a
    // verify window, a batched step) or a prompt's rows, whose halves its products share (tsg_metal_step.h), or a few rows of a Q4_K or Q5_K one
    // where their largest value is known (tsg_metal_few_rows.h). Not in a diffusion program's graphs or a rank's, whose runs take no nodes of
    // TensorSharp's own. Null: the backend's own product.
    ggml_tensor* dense_rows(TsgGraph* g, ggml_tensor* w, ggml_tensor* x)
    {
#if defined(TSG_GGML_USE_METAL)
        const std::int64_t rows = x->ne[1] * x->ne[2] * x->ne[3];
        if (g_backend_type != BACKEND_TYPE_METAL || g->ranked || g->wide_token_products || g->dit_regions != 0 || g->fast_convs != 0
            || w->ne[2] != 1 || w->ne[3] != 1 || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->ne[0] != w->ne[0])
            return nullptr;
        x = few_experts_normed(g, x);
        if (g->prompt_int8 && x->ne[2] == 1 && x->ne[3] == 1 && resident_weight(g, w) && !tsg::bonsai_any_transform()
            && tsg::metal_step_available(graph_backend(g), tsg::METAL_STEP_PROMPT_INT8) && tsg::metal_graph_ops_available(graph_backend(g)))
            if (ggml_tensor* r = int8_product(g, w, x)) return r;
        const bool many = tsg::metal_step_takes_rows(w->type, w->ne[0], w->ne[1], static_cast<std::int64_t>(w->nb[1]), rows);
        float unit = 0.0f;
        if (!many && !tsg::metal_step_takes_dense(w->type, w->ne[0], w->ne[1], static_cast<std::int64_t>(w->nb[1]), rows))
        {
            if (!tsg::metal_few_rows_available(graph_backend(g)) || !tsg::metal_few_dense_takes(w, rows)) return nullptr;
            unit = tsg::metal_few_dense_unit(rows_most(g, x));
            if (!(unit > 0.0f)) return nullptr;
            if (x->ne[2] == 1 && x->ne[3] == 1) x = few_rows_squared(g, x);
        }
        const ggml_tensor* base = w;
        while (base->view_src != nullptr) base = base->view_src;
        const Leaf* leaf = leaf_of(g, base);
        if (leaf == nullptr || leaf->role != LEAF_WEIGHT || leaf->host_only || tsg::bonsai_any_transform()
            || !tsg::metal_step_available(graph_backend(g), tsg::METAL_STEP_DENSE) || !tsg::metal_graph_ops_available(graph_backend(g)))
            return nullptr;
        ggml_tensor* in = nullptr;
        if (many) in = half_rows_of(g, x);
        else in = matrix_rows(g, x);
        ggml_tensor* out = owned_node(g, unit > 0.0f ? TSG_METAL_FEW_DENSE : TSG_GRAPH_DENSE_ROWS, w->ne[1], rows, 1, 1, { w, in }, 0, "a dense product");
        if (unit > 0.0f) g->owned_descs.back().f0 = unit;
        if (many && w->type == GGML_TYPE_F32) g->float_rows[out] = x;
        return x->ne[2] == 1 && x->ne[3] == 1 ? out : ggml_reshape_4d(g->ctx, out, w->ne[1], x->ne[1], x->ne[2], x->ne[3]);
#else
        (void) g; (void) w; (void) x;
        return nullptr;
#endif
    }

    // The routed experts of a step of few rows on ggml_metal (ggml_mul_mat_id: experts [K, N, E] of a bound Q5_K or Q6_K stack,
    // F32 inputs [K, 1 or routes, rows], ids [routes, rows], 1 to 16 rows: a decode step, a verify window, a batched step, a
    // short prompt tail) as TensorSharp's kernel, whose values are ggml-metal's bit for bit (tsg_metal_kq.h). Not in a
    // diffusion program's graphs, whose offload runs no nodes of TensorSharp's own. Null: the backend's own product.
    ggml_tensor* kq_experts(TsgGraph* g, ggml_tensor* as, ggml_tensor* b, ggml_tensor* ids)
    {
#if defined(TSG_GGML_USE_METAL)
        const std::int64_t routes = ids->ne[0], rows = ids->ne[1];
        if (g_backend_type != BACKEND_TYPE_METAL || g->ranked || g->wide_token_products || g->dit_regions != 0 || g->fast_convs != 0
            || !tsg::metal_kq_takes_experts(as->type, as->ne[0], as->ne[1], static_cast<std::int64_t>(as->nb[1]), routes, rows))
            return nullptr;
        const ggml_tensor* base = as;
        while (base->view_src != nullptr) base = base->view_src;
        Leaf* leaf = leaf_of(g, base);
        const char* why = as->ne[3] != 1 ? "the stack is not [K, N, experts]"
            : b->type != GGML_TYPE_F32 || b->nb[0] != sizeof(float) ? "the inputs are not F32 rows"
            : b->ne[0] != as->ne[0] || (b->ne[1] != 1 && b->ne[1] != routes) || b->ne[2] != rows || b->ne[3] != 1 ? "the inputs are not [K, 1 or routes, rows]"
            : ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(std::int32_t) || ids->ne[2] != 1 || ids->ne[3] != 1 ? "the ids are not I32 [routes, rows]"
            : tsg::bonsai_any_transform() ? "a weight transform is registered"
            : leaf == nullptr || leaf->role != LEAF_WEIGHT ? "the stack is not a bound weight"
            : leaf->host_only ? "the stack stays on the host"
            : !tsg::metal_kq_available(graph_backend(g)) || !tsg::metal_graph_ops_available(graph_backend(g)) ? "the kernels do not run on this GPU"
            : nullptr;
        if (why != nullptr)
        {
            // Said once under TS_METAL_MOE_GROUPED_STATS=1: a model whose experts were expected on the kernel and are not.
            static std::atomic<bool> said{false};
            static const bool stats = [] { const char* e = std::getenv("TS_METAL_MOE_GROUPED_STATS"); return e != nullptr && e[0] == '1'; }();
            if (stats && !said.exchange(true))
                std::fprintf(stderr, "[block-quant experts] not taken: %s (%s experts [%lld, %lld, %lld], %lld routes, %lld rows)\n", why,
                             ggml_type_name(as->type), static_cast<long long>(as->ne[0]), static_cast<long long>(as->ne[1]),
                             static_cast<long long>(as->ne[2]), static_cast<long long>(routes), static_cast<long long>(rows));
            return nullptr;
        }
        return owned_node(g, TSG_GRAPH_KQ_EXPERTS, as->ne[1], routes, rows, 1, { as, b, ids }, 0, "a block-quant experts product");
#else
        (void) g; (void) as; (void) b; (void) ids;
        return nullptr;
#endif
    }

#if defined(TSG_GGML_USE_CUDA)
    // silu(gate) * up of two INT4 products of one shape and one token tensor as one node that writes the activated rows alone
    // (ggml-cuda fuses its own products and their GLU the same way), or null. The two products leave the graph unless
    // something else reads them.
    ggml_tensor* int4_gated_product(TsgGraph* g, ggml_tensor* gate, ggml_tensor* up)
    {
        if (g_backend_type != BACKEND_TYPE_CUDA || owned_kind(gate) != TSG_GRAPH_INT4_PRODUCT || owned_kind(up) != TSG_GRAPH_INT4_PRODUCT
            || gate->src[0] != up->src[0] || !ggml_are_same_shape(gate, up))
            return nullptr;
        const auto weight_of = [](const ggml_tensor* t)
        {
            const auto* p = reinterpret_cast<const ggml_custom_op_params*>(t->op_params);
            return static_cast<const tsg::Int4Groups*>(static_cast<const tsg_dsv4_fused_desc*>(p->userdata)->object);
        };
        g->int4_pairs.push_back({ weight_of(gate), weight_of(up) });
        ggml_tensor* out = owned_node(g, TSG_GRAPH_INT4_GATED_PRODUCT, gate->ne[0], gate->ne[1], 1, 1, { gate->src[0] }, 0, "a gated INT4 product");
        g->owned_descs.back().object = &g->int4_pairs.back();
        return out;
    }
#endif

    // A float weight's product at GraphProductPrecision.ExactRows: [K, N] · [K, C] -> [N, C], every column reduced in one order
    // whatever C. ggml_cuda: TensorSharp's kernel (TSG_GRAPH_ROWS_PRODUCT on the fused-op backend: K in parts, fmaf lanes,
    // fixed shuffle tree, the parts in order; a tile of columns reads each weight once). Elsewhere each column its own
    // mat-vec (the batched [K, 1, C] product, which ggml's mat-vec kernels reduce per column; one column a plain product): the
    // form the families emitted before the kernel, unchanged.
    ggml_tensor* exact_rows_product(TsgGraph* g, ggml_tensor* w, ggml_tensor* x)
    {
        ggml_context* ctx = g->ctx;
        const std::int64_t k = w->ne[0], n = w->ne[1], columns = ggml_nelements(x) / std::max<std::int64_t>(1, x->ne[0]);
        if (x->ne[0] != k) throw std::runtime_error("graph builder: an exact-rows product's x is not [" + std::to_string(k) + ", columns]");
#if defined(TSG_GGML_USE_CUDA)
        const bool floating = w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16;
        if (g_backend_type == BACKEND_TYPE_CUDA && floating && w->ne[2] == 1 && w->ne[3] == 1 && w->nb[0] == ggml_type_size(w->type)
            && x->type == GGML_TYPE_F32)
        {
            ggml_tensor* xc = ggml_reshape_2d(ctx, ggml_is_contiguous(x) ? x : ggml_cont(ctx, x), k, columns);
            const std::int64_t parts = tsg_rows_product_parts(k, TSG_ROWS_PRODUCT_PART);
            ggml_tensor* out = owned_node(g, TSG_GRAPH_ROWS_PRODUCT, n * columns * (parts > 1 ? parts + 1 : 1), 1, 1, 1, { w, xc },
                                          TSG_ROWS_PRODUCT_PART, "an exact-rows product");
            return ggml_view_2d(ctx, out, n, columns, static_cast<std::size_t>(n) * sizeof(float), 0);
        }
        if (g_backend_type == BACKEND_TYPE_CUDA)
        {
            static std::atomic<bool> said{false};
            warn_once(said, "an exact-rows product of a " + std::string(ggml_type_name(w->type)) + " weight runs each column as its own "
                      "ggml mat-vec on ggml_cuda (TensorSharp's kernel takes F32, F16 and BF16 matrices): every column reads the whole weight");
        }
#endif
        if (columns == 1) return weight_product(g, w, x, 0);
        ggml_tensor* xc = ggml_is_contiguous(x) ? x : ggml_cont(ctx, x);
        ggml_tensor* r = weight_product(g, w, ggml_reshape_3d(ctx, xc, k, 1, columns), 0);
        return ggml_reshape_2d(ctx, r, n, columns);
    }

    // The kind of one of TensorSharp's own graph ops (owned_node); 0 for any other node.
    int owned_kind(const ggml_tensor* t)
    {
        if (t == nullptr || t->op != GGML_OP_CUSTOM) return 0;
        const auto* p = reinterpret_cast<const ggml_custom_op_params*>(t->op_params);
        const auto* d = static_cast<const tsg_dsv4_fused_desc*>(p->userdata);
        return p->fun == tsg_dsv4_fused_cpu && d != nullptr && d->magic == TSG_DSV4_FUSED_MAGIC ? d->kind : 0;
    }

    // The descriptor of a node that owned_kind knows, which the builder may still change.
    tsg_dsv4_fused_desc* owned_desc(const ggml_tensor* t)
    {
        return static_cast<tsg_dsv4_fused_desc*>(reinterpret_cast<const ggml_custom_op_params*>(t->op_params)->userdata);
    }

    static_assert(TSG_GRAPH_PROMPT_EXPERTS < TSG_INKLING_CLIP && TSG_SHARED_EXPERT_GATE < TSG_GRAPH_DENSE_ROWS, "two nodes of one kind");

    bool is_owned_node(const ggml_tensor* t)
    {
        const int kind = owned_kind(t);
#if defined(TSG_GGML_USE_METAL)
        // try_serve_decode_attention_metal, try_serve_sequence_rows_metal, try_serve_step_attention_metal, try_serve_index_keys_metal,
        // try_serve_gdn_step_metal, try_serve_gdn_prompt_metal, try_selected_attention, try_serve_delta_product, try_lower_wide,
        // try_lower_prompt_experts, int8_product
        if ((kind >= TSG_METAL_DECODE_ATTENTION && kind <= TSG_METAL_STEP_KEYS)
            || (kind >= TSG_METAL_GDN_ROWS && kind <= TSG_METAL_GDN_WINDOWS) || (kind >= tsm::TSG_METAL_GDN_PROMPT && kind <= tsm::TSG_METAL_SELECTED_ATTENTION)
            || (kind >= TSG_DELTA_PRODUCT && kind <= TSG_METAL_FEW_DENSE) || kind == TSG_METAL_INT8_ROWS || kind == TSG_METAL_INT8_DENSE || kind == TSG_METAL_INT8_PLANES || kind == TSG_METAL_FEW_ROUTES) return true;
#endif
        return kind == TSG_GRAPH_QUANT_ROUND || kind == TSG_GRAPH_POOL_MAX_1D || kind == TSG_GRAPH_TOP_K || kind == TSG_GRAPH_INT4_PRODUCT
            || kind == TSG_GRAPH_GQA_ATTENTION || kind == TSG_GRAPH_KQ_EXPERTS || kind == TSG_GRAPH_PROMPT_EXPERTS
            || (kind >= TSG_GRAPH_DENSE_ROWS && kind <= TSG_GRAPH_STEP_NGRAM);
    }

    // TOP ranks SCORES's rows: ggml's top-k (GGML_OP_TOP_K) or TensorSharp's wide one (TSG_GRAPH_TOP_K, OP_TOP_K on ggml_cuda
    // past 1,024 columns), so a fusion that ranks the scores itself still finds the picks it replaces.
    bool top_k_of(const ggml_tensor* top, const ggml_tensor* scores)
    {
        if (top == nullptr || scores == nullptr || top->src[0] != scores) return false;
        if (top->op == GGML_OP_TOP_K) return true;
        if (top->op != GGML_OP_CUSTOM) return false;
        const auto* p = reinterpret_cast<const ggml_custom_op_params*>(top->op_params);
        const auto* d = static_cast<const tsg_dsv4_fused_desc*>(p->userdata);
        return p->fun == tsg_dsv4_fused_cpu && d != nullptr && d->magic == TSG_DSV4_FUSED_MAGIC && d->kind == TSG_GRAPH_TOP_K;
    }

    ggml_tensor* build_quant_round(TsgGraph* g, ggml_tensor* x, int mode)
    {
        require_f32(x, "QuantRound", "x");
        if (mode < 0 || mode > 2) throw std::runtime_error("graph builder: QuantRound's mode is 0 (FP8), 1 (MXFP4) or 2 (NVFP4)");
        const std::int64_t block = mode == 2 ? 16 : 32;
        if (x->ne[0] % block != 0)
            throw std::runtime_error("graph builder: QuantRound mode " + std::to_string(mode) + " rounds rows of whole " + std::to_string(block)
                                     + "-value blocks; x is " + shape_of(x));
        if (!ggml_is_contiguous(x)) x = ggml_cont(g->ctx, x);
        return owned_node(g, TSG_GRAPH_QUANT_ROUND, x->ne[0], x->ne[1], x->ne[2], x->ne[3], { x }, mode, "QuantRound");
    }

    ggml_tensor* build_pool_max_1d(TsgGraph* g, ggml_tensor* x, ggml_tensor* pins, std::int64_t block)
    {
        require_f32(x, "PoolMax1d", "x");
        if (block < 1 || block > INT32_MAX) throw std::runtime_error("graph builder: PoolMax1d's block is 1 column at least");
        if (!ggml_is_contiguous(x)) x = ggml_cont(g->ctx, x);
        const std::int64_t rows = ggml_nrows(x);
        if (pins != nullptr)
        {
            if (pins->type != GGML_TYPE_I32 || ggml_nelements(pins) < rows)
                throw std::runtime_error("graph builder: PoolMax1d's pins must be I32, one a row (" + std::to_string(rows) + "); they are "
                                         + shape_of(pins));
            if (!ggml_is_contiguous(pins)) pins = ggml_cont(g->ctx, pins);
        }
        return owned_node(g, TSG_GRAPH_POOL_MAX_1D, (x->ne[0] + block - 1) / block, x->ne[1], x->ne[2], x->ne[3], { x, pins },
                          static_cast<int>(block), "PoolMax1d");
    }

    // An owned node on the host (ggml_vulkan): its operands read back after everything before it finished, the CPU code over
    // host copies, the result uploaded.
    bool owned_node_host_run(ggml_tensor* node, void*)
    {
        try
        {
            const auto* p = reinterpret_cast<const ggml_custom_op_params*>(node->op_params);
            ggml_init_params params{ 0, nullptr, false };
            params.mem_size = ggml_nbytes(node) + 8 * ggml_tensor_overhead() + 256;
            for (int i = 0; i < GGML_MAX_SRC && node->src[i] != nullptr; i++) params.mem_size += ggml_nbytes(node->src[i]) + 64;
            ggml_context* host = ggml_init(params);
            if (host == nullptr) throw std::runtime_error("no host memory for the node's copies");
            struct Free { ggml_context* c; ~Free() { ggml_free(c); } } free_host{ host };
            ggml_tensor* dst = ggml_new_tensor(host, node->type, GGML_MAX_DIMS, node->ne);
            for (int i = 0; i < GGML_MAX_SRC && node->src[i] != nullptr; i++)
            {
                const ggml_tensor* src = node->src[i];
                if (!ggml_is_contiguous(src)) throw std::runtime_error("an operand is not contiguous");
                ggml_tensor* copy = ggml_new_tensor(host, src->type, GGML_MAX_DIMS, src->ne);
                ggml_backend_tensor_get(src, copy->data, 0, ggml_nbytes(src));
                dst->src[i] = copy;
            }
            tsg_dsv4_fused_cpu(dst, 0, 1, p->userdata);
            ggml_backend_tensor_set(node, dst->data, 0, ggml_nbytes(node));
            return true;
        }
        catch (const std::exception& e)
        {
            set_last_error(std::string("graph builder: an owned node on the host failed: ") + e.what());
            return false;
        }
    }

    // The same on a discrete ggml_vulkan device (tsg::vulkan_queued_transfers), its transfers queued on the backend's own
    // command buffer through pinned memory (the device's host buffer type): the operands read behind the stretch before the
    // node and waited for with it, the result written in front of the stretch after it (ggml_backend_vk_graph_compute opens
    // every graph with a full barrier). One wait a node where there were four: the stretch's, an idle synchronize, and the
    // synchronous read and write on fences of their own. The same bytes and CPU code, so the same results. DeepSeek V4.1
    // rounds every layer's key (QuantRound) on the host at each step. A layout ggml-vulkan's asynchronous copies do not take
    // runs the synchronous way.
    namespace
    {
        struct OwnedNodeIo
        {
            std::mutex mutex;
            ggml_backend_t backend = nullptr;
            ggml_backend_buffer_t buffer = nullptr;
            std::size_t size = 0;
        };
        OwnedNodeIo g_owned_node_io;

        // ggml-vulkan frees its pinned allocations with its static instance at exit, after the device: free ours first.
        void owned_node_io_free_at_exit()
        {
            std::unique_lock<std::mutex> lock(g_owned_node_io.mutex, std::try_to_lock);
            if (!lock.owns_lock()) return;
            if (g_owned_node_io.buffer != nullptr) ggml_backend_buffer_free(g_owned_node_io.buffer);
            g_owned_node_io.buffer = nullptr;
            g_owned_node_io.size = 0;
            g_owned_node_io.backend = nullptr;
        }

        std::size_t owned_io_round(std::size_t bytes) { return (bytes + 255) / 256 * 256; }
    }

    bool owned_node_host_run_queued(ggml_tensor* node, void* ctx)
    {
        auto* backend = static_cast<ggml_backend_t>(ctx);
        ggml_backend_buffer_type_t device_buft = ggml_backend_get_default_buffer_type(backend);
        auto takes = [device_buft](const ggml_tensor* t) {
            const ggml_tensor* b = t->view_src != nullptr ? t->view_src : t;
            return b->buffer != nullptr && t->data != nullptr && ggml_backend_buffer_get_type(b->buffer) == device_buft;
        };
        bool queued = takes(node);
        std::size_t need = owned_io_round(ggml_nbytes(node));
        for (int i = 0; i < GGML_MAX_SRC && node->src[i] != nullptr; i++)
        {
            queued = queued && takes(node->src[i]) && ggml_is_contiguous(node->src[i]);
            need += owned_io_round(ggml_nbytes(node->src[i]));
        }
        // Not queued: the stretch before it was submitted without a wait (the offload is queued), so wait for it first.
        auto synchronous = [&] { tsg::sync_backend(backend); return owned_node_host_run(node, nullptr); };
        if (!queued || tsg::host_moe_seam_fault(tsg::kSeamFaultPinnedUnavailable)) return synchronous();
        try
        {
            std::lock_guard<std::mutex> lock(g_owned_node_io.mutex);
            OwnedNodeIo& io = g_owned_node_io;
            if (io.buffer == nullptr || io.size < need || io.backend != backend)
            {
                // Nothing queued may still read the arena: the last node's result copy waits in front of a stretch.
                if (io.backend != nullptr) tsg::sync_backend(io.backend);
                if (io.buffer != nullptr) ggml_backend_buffer_free(io.buffer);
                io.buffer = nullptr;
                io.size = 0;
                io.backend = nullptr;
                ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
                if (host_buft == nullptr) return synchronous();
                static std::once_flag s_exit;
                std::call_once(s_exit, [] { std::atexit(owned_node_io_free_at_exit); });
                io.buffer = ggml_backend_buft_alloc_buffer(host_buft, std::max<std::size_t>(need, 1u << 20));
                // ggml-vulkan falls back to an ordinary CPU buffer when it cannot pin: its copies would stage and wait.
                if (io.buffer != nullptr && ggml_backend_buffer_get_type(io.buffer) != host_buft)
                {
                    ggml_backend_buffer_free(io.buffer);
                    io.buffer = nullptr;
                }
                if (io.buffer == nullptr) return synchronous();
                io.size = ggml_backend_buffer_get_size(io.buffer);
                io.backend = backend;
            }
            auto* base = static_cast<std::uint8_t*>(ggml_backend_buffer_get_base(io.buffer));
            const auto* p = reinterpret_cast<const ggml_custom_op_params*>(node->op_params);
            ggml_init_params params{ (GGML_MAX_SRC + 1) * ggml_tensor_overhead() + 256, nullptr, true };
            ggml_context* host = ggml_init(params);
            if (host == nullptr) throw std::runtime_error("no host memory for the node's copies");
            struct Free { ggml_context* c; ~Free() { ggml_free(c); } } free_host{ host };
            ggml_tensor* dst = ggml_new_tensor(host, node->type, GGML_MAX_DIMS, node->ne);
            std::size_t offset = 0;
            dst->data = base + offset;
            offset += owned_io_round(ggml_nbytes(node));
            for (int i = 0; i < GGML_MAX_SRC && node->src[i] != nullptr; i++)
            {
                const ggml_tensor* src = node->src[i];
                ggml_tensor* copy = ggml_new_tensor(host, src->type, GGML_MAX_DIMS, src->ne);
                copy->data = base + offset;
                offset += owned_io_round(ggml_nbytes(src));
                ggml_backend_tensor_get_async(backend, src, copy->data, 0, ggml_nbytes(src));
                dst->src[i] = copy;
            }
            tsg::sync_backend(backend);   // the stretch before the node and the operands' reads
            tsg_dsv4_fused_cpu(dst, 0, 1, p->userdata);
            ggml_backend_tensor_set_async(backend, node, dst->data, 0, ggml_nbytes(node));
            return true;
        }
        catch (const std::exception& e)
        {
            set_last_error(std::string("graph builder: an owned node on the host failed: ") + e.what());
            return false;
        }
    }

    bool owned_node_wanted(const ggml_tensor* node, void*) { return is_owned_node(node); }

#if defined(TSG_GGML_USE_METAL)
    void owned_node_metal_flush(void*)
    {
        tsg::metal_w4a8_flush();
        tsg::metal_nodes_flush();
        tsg::metal_decode_attn_flush();
    }
    bool owned_node_metal_kernel(ggml_tensor* node, void* backend)
    {
        if (owned_kind(node) >= TSG_METAL_DECODE_ATTENTION && owned_kind(node) <= TSG_METAL_DECODE_ROW_READS)
        {
            tsg::metal_w4a8_flush();
            tsg::metal_nodes_flush();
            return tsg::metal_decode_attn_run(static_cast<ggml_backend_t>(backend), node, graph_node_profile_enabled());
        }
        tsg::metal_decode_attn_flush();
        if (owned_kind(node) == TSG_GRAPH_INT4_PRODUCT)
        {
            tsg::metal_nodes_flush();
            return tsg::metal_w4a8_run(static_cast<ggml_backend_t>(backend), node, graph_node_profile_enabled());
        }
        tsg::metal_w4a8_flush();
        if (owned_kind(node) == TSG_GRAPH_KQ_EXPERTS)
            return tsg::metal_kq_run(static_cast<ggml_backend_t>(backend), node, graph_node_profile_enabled());
        if (owned_kind(node) == tsm::TSG_METAL_GDN_PROMPT)
            return tsm::gdn_prompt_run(static_cast<ggml_backend_t>(backend), node, graph_node_profile_enabled());
        if (owned_kind(node) == tsm::TSG_METAL_SELECTED_ATTENTION)
            return tsm::selected_attention_run(static_cast<ggml_backend_t>(backend), node, graph_node_profile_enabled());
        if ((owned_kind(node) >= TSG_GRAPH_DENSE_ROWS && owned_kind(node) <= TSG_GRAPH_STEP_HC_WRITE) || owned_kind(node) == TSG_GRAPH_STEP_NGRAM
            || (owned_kind(node) >= TSG_GRAPH_HALF_ROWS && owned_kind(node) <= TSG_GRAPH_GDN_OUTPUTS))
            return tsg::metal_step_run(static_cast<ggml_backend_t>(backend), node, graph_node_profile_enabled());
        if (owned_kind(node) >= TSG_METAL_GDN_ROWS && owned_kind(node) <= TSG_METAL_GDN_WINDOWS)
            return tsg::metal_gdn_step_run(static_cast<ggml_backend_t>(backend), node, graph_node_profile_enabled());
        if (owned_kind(node) >= TSG_DELTA_PRODUCT && owned_kind(node) <= TSG_DELTA_PRODUCT_COMMIT)
            return tsg::metal_delta_product_run(static_cast<ggml_backend_t>(backend), node, graph_node_profile_enabled());
        if (owned_kind(node) == TSG_WIDE_RESIDUAL)
            return tsg::metal_wide_run(static_cast<ggml_backend_t>(backend), node, graph_node_profile_enabled());
        if (owned_kind(node) == TSG_METAL_FEW_EXPERTS || owned_kind(node) == TSG_METAL_FEW_DENSE || owned_kind(node) == TSG_METAL_FEW_ROUTES)
            return tsg::metal_few_rows_run(static_cast<ggml_backend_t>(backend), node, graph_node_profile_enabled());
        if (owned_kind(node) == TSG_METAL_INT8_ROWS || owned_kind(node) == TSG_METAL_INT8_DENSE || owned_kind(node) == TSG_METAL_INT8_PLANES)
            return tsg::metal_int8_run(static_cast<ggml_backend_t>(backend), node, graph_node_profile_enabled());
        if (owned_kind(node) >= TSG_METAL_STEP_ATTENTION && owned_kind(node) <= TSG_METAL_STEP_KEYS)
            return tsg::metal_step_attn_run(static_cast<ggml_backend_t>(backend), node, graph_node_profile_enabled());
        if (owned_kind(node) == TSG_GRAPH_DRAFT_CONV || owned_kind(node) == TSG_GRAPH_DRAFT_WALK)
            return tsg::metal_draft_run(static_cast<ggml_backend_t>(backend), node, graph_node_profile_enabled());
        if (owned_kind(node) == TSG_GRAPH_PROMPT_EXPERTS)
            return tsg::metal_prompt_experts_run(static_cast<ggml_backend_t>(backend), node, graph_node_profile_enabled());
        if (owned_kind(node) == TSG_GRAPH_FULL_ATTENTION)
            return tsg::metal_full_attention_run(static_cast<ggml_backend_t>(backend), node, graph_node_profile_enabled());
        if (owned_kind(node) == TSG_GRAPH_PROMPT_ATTENTION)
            return tsg::metal_prompt_attention_run(static_cast<ggml_backend_t>(backend), node, graph_node_profile_enabled());
        if (owned_kind(node) == TSG_GRAPH_PROMPT_PICKS)
            return tsg::metal_prompt_picks_run(static_cast<ggml_backend_t>(backend), node, graph_node_profile_enabled());
        tsg::metal_nodes_flush();
        if (owned_kind(node) == TSG_GRAPH_GQA_ATTENTION)
            return tsg::metal_gqa_attention_run(static_cast<ggml_backend_t>(backend), node, graph_node_profile_enabled());
        return tsg::metal_graph_ops_run(static_cast<ggml_backend_t>(backend), node, graph_node_profile_enabled());
    }
    bool owned_node_metal_run(ggml_tensor* node, void* backend)
    {
        tsg::metal_nodes_kind(owned_kind(node));
        if (tsg::metal_stream_stats() < 2) return owned_node_metal_kernel(node, backend);
        // The diagnostic's level 2: every kernel in a command buffer of its own, named by its kind and operands; level 3: every phase of the nodes' encoder in
        // one, named by its kernels.
        const ggml_tensor* a = node->src[0];
        if (tsg::metal_stream_stats() == 3)
        {
            tsg::metal_nodes_name(std::to_string(owned_kind(node)) + (a != nullptr ? std::string(" ") + ggml_type_name(a->type) + " " + std::to_string(a->ne[0]) + "x" + std::to_string(node->ne[0]) : ""));
            return owned_node_metal_kernel(node, backend);
        }
        owned_node_metal_flush(nullptr);
        char text[160];
        std::snprintf(text, sizeof(text), "own kind %d %s [%lld, %lld] -> [%lld, %lld, %lld]", owned_kind(node),
                      a != nullptr ? ggml_type_name(a->type) : "-", a != nullptr ? static_cast<long long>(a->ne[0]) : 0LL,
                      a != nullptr ? static_cast<long long>(a->ne[1]) : 0LL, static_cast<long long>(node->ne[0]),
                      static_cast<long long>(node->ne[1]), static_cast<long long>(node->ne[2]));
        tsg::metal_stream_label(text);
        const bool ran = owned_node_metal_kernel(node, backend);
        owned_node_metal_flush(nullptr);
        return ran;
    }
    bool owned_node_metal_finish(void*)
    {
        const bool products = tsg::metal_w4a8_finish(), own = tsg::metal_nodes_finish(), attention = tsg::metal_gqa_attention_finish(),
                   nodes = tsg::metal_graph_ops_finish(), decode = tsg::metal_decode_attn_finish();
        return products && own && attention && nodes && decode;
    }
    // The streamed graph's inputs that are still being read (upload_run_inputs), by the first node that reads each: the work
    // from that node on is held back until the bytes are there, while the device runs the nodes before it.
    struct StreamLate
    {
        ggml_cgraph* graph = nullptr;
        const std::vector<tsg::HostMoeLateInput>* list = nullptr;
        std::size_t next = 0;
        int at = 0;   // the nodes before it are encoded
        bool join = false;   // step_joins
        bool before(int node) const { return list != nullptr && next < list->size() && (*list)[next].node <= node; }
        void hold()
        {
            owned_node_metal_flush(nullptr);
            tsg::metal_stream_hold((*list)[next++].land);
        }
    };
    thread_local StreamLate t_stream_late;

    // The owned nodes whose kernels have an encoder of their own (owned_node_metal_kernel): none of another node runs beside them.
    bool encoded_apart(int kind)
    {
        return (kind >= TSG_METAL_DECODE_ATTENTION && kind <= TSG_METAL_DECODE_ROW_READS) || kind == TSG_GRAPH_INT4_PRODUCT || kind == TSG_GRAPH_GQA_ATTENTION
            || kind == TSG_GRAPH_QUANT_ROUND || kind == TSG_GRAPH_POOL_MAX_1D || kind == TSG_GRAPH_TOP_K;
    }

    // Whether a graph's kernels, ggml's among them, run beside each other as far as their operands allow: those of a step of few rows with routed experts, whose
    // products leave the device room for the mixer's. More rows fill it, and what stands beside them then waits longer than it saves (M5 Pro, Mistral 5 Nano: a
    // plain step 14.9 -> 14.3 ms and one of 8 rows 28.1 -> 27.7, but one of 16 rows 36.1 -> 36.5 and a block draft, which has no experts, 5.4 -> 5.7).
    bool step_joins(const TsgGraph* g) { return g->few_experts_rows > 0 && g->few_experts_rows <= tsg::kMetalFewDenseRows && tsg::metal_nodes_join(); }

    // Whether ggml's nodes [from, to) between two owned ones of such a step go into the encoder that the owned ones share (tsg_metal_encoder.h): where one of the
    // two is in it, and where they are few. A long stretch has the encoders and the command buffers that ggml-metal's own graph compute would give it.
    bool joins_owned(ggml_cgraph* graph, int from, int to)
    {
        constexpr int kMost = 64;
        const auto shares = [graph](int i) {
            const ggml_tensor* t = i >= 0 && i < ggml_graph_n_nodes(graph) ? ggml_graph_node(graph, i) : nullptr;
            return t != nullptr && is_owned_node(t) && !encoded_apart(owned_kind(t));
        };
        if (!shares(from - 1) && !shares(to)) return false;
        int work = 0;
        for (int i = from; i < to && work <= kMost; i++)
        {
            const ggml_tensor* t = ggml_graph_node(graph, i);
            work += t->op != GGML_OP_NONE && t->op != GGML_OP_VIEW && t->op != GGML_OP_RESHAPE && t->op != GGML_OP_PERMUTE && t->op != GGML_OP_TRANSPOSE;
        }
        return work <= kMost;
    }

    // Per node, whether its kernels may run ahead of the graph's order: those in the shared encoder.
    std::vector<bool> nodes_ahead(ggml_cgraph* graph)
    {
        const int n = ggml_graph_n_nodes(graph);
        std::vector<bool> ahead(static_cast<std::size_t>(n), false);
        for (int i = 0; i < n;)
        {
            int to = i;
            while (to < n && !is_owned_node(ggml_graph_node(graph, to))) to++;
            const bool joined = to > i ? joins_owned(graph, i, to) : !encoded_apart(owned_kind(ggml_graph_node(graph, to++)));
            for (; i < to; i++) ahead[static_cast<std::size_t>(i)] = joined;
        }
        return ahead;
    }

    // ggml's nodes [from, to) of the stream's graph, in the encoder of TensorSharp's own if they `join` it.
    bool metal_stream_nodes(ggml_backend_t backend, ggml_cgraph* graph, int from, int to, bool join)
    {
        if (!join)
        {
            owned_node_metal_flush(nullptr);
            return tsg::metal_stream_ggml(graph, from, to);
        }
        tsg::metal_w4a8_flush();
        tsg::metal_decode_attn_flush();
        return tsg::metal_nodes_ggml(backend, graph, from, to);
    }

    ggml_status metal_stream_stretch(ggml_cgraph* graph, int from, int to, void* ctx)
    {
        const auto backend = static_cast<ggml_backend_t>(ctx);
        StreamLate& late = t_stream_late;
        const bool join = late.join && joins_owned(graph, from, to);
        while (late.before(to - 1))
        {
            const int reader = std::max(from, (*late.list)[late.next].node);
            if (reader > from && !metal_stream_nodes(backend, graph, from, reader, join)) return GGML_STATUS_FAILED;
            late.hold();
            from = reader;
        }
        late.at = to;
        return metal_stream_nodes(backend, graph, from, to, join) ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    bool owned_node_metal_stream_run(ggml_tensor* node, void* backend)
    {
        StreamLate& late = t_stream_late;
        if (late.list != nullptr && late.next < late.list->size())
        {
            while (late.at < ggml_graph_n_nodes(late.graph) && ggml_graph_node(late.graph, late.at) != node) late.at++;
            while (late.before(late.at)) late.hold();
        }
        return owned_node_metal_run(node, backend);
    }
#endif

    // The owned nodes of a graph on ggml_metal or ggml_vulkan, as a NodeOffload: ggml runs the stretches between them;
    // ggml_metal queues each node's kernel behind the stretch before it (no wait; `finish` waits for the last one),
    // ggml_vulkan runs the node on the host: on a discrete device behind the stretch before it, with its transfers queued
    // (owned_node_host_run_queued), else after waiting. Also the host-MoE segments' offload (host_moe_execute_segments).
    tsg::NodeOffload owned_offload(ggml_backend_t backend)
    {
        tsg::NodeOffload offload;
        offload.wants = owned_node_wanted;
#if defined(TSG_GGML_USE_METAL)
        if (g_backend_type == BACKEND_TYPE_METAL)
        {
            offload.run = owned_node_metal_run;
            offload.ctx = backend;
            offload.queued = true;
            offload.flush = owned_node_metal_flush;
            offload.finish = owned_node_metal_finish;
            return offload;
        }
#endif
        if (tsg::vulkan_queued_transfers(backend))
        {
            offload.run = owned_node_host_run_queued;
            offload.ctx = backend;
            offload.queued = true;
            return offload;
        }
        offload.run = owned_node_host_run;
        offload.queued = false;
        return offload;
    }

#if defined(TSG_GGML_USE_METAL)
    // The stream answered that a graph failed: on the device, unless an input that landed while it ran said why.
    void stream_failed()
    {
        if (g_last_error.empty()) set_last_error("graph builder: a command buffer of the graph failed on the device.");
    }
#endif

    // A graph holding owned nodes on ggml_metal or ggml_vulkan (owned_offload), complete when this returns. With
    // `queued` (ggml_metal's stream): submitted when this returns with *queued set, and complete, with its answer, after
    // tsg::metal_stream_wait; what the caller queues on the backend before that (the result reads) runs behind the
    // graph, so the host waits for the device once a graph instead of twice. `late`: the inputs still being read, sorted by
    // node, which land while the stream's graph runs, or before a graph without one. `leaves`: the caller returns with the
    // work queued (TSGgml_GraphRunQueued).
    // `ahead`: the graph shares nothing with the work held back (tsg::metal_stream_held), which goes behind it.
    ggml_status run_owned_offload(ggml_backend_t backend, ggml_cgraph* graph, const char* tag, bool* queued = nullptr,
                                  const std::vector<tsg::HostMoeLateInput>* late = nullptr, bool leaves = false, bool ahead = false, bool join = false)
    {
        tsg::NodeOffload offload = owned_offload(backend);
        if (queued != nullptr) *queued = false;
        bool streamed = false;
#if defined(TSG_GGML_USE_METAL)
        // The graph's stretches and kernels share command buffers; the profiler times each by itself.
        streamed = g_backend_type == BACKEND_TYPE_METAL && !graph_node_profile_enabled()
            && tsg::metal_stream_begin(backend, graph, tag, ahead ? tsg::StreamPlace::Ahead : tsg::StreamPlace::InTurn);
        if (streamed)
        {
            offload.stretch = metal_stream_stretch;
            offload.run = owned_node_metal_stream_run;
            t_stream_late = StreamLate{ graph, late, 0, 0, join };
            if (leaves) tsg::metal_stream_delay();
        }
#endif
        if (!streamed)
        {
            host_read_barrier();   // outside the stream nothing orders this graph behind one left queued
            if (late != nullptr)
                for (const tsg::HostMoeLateInput& input : *late)
                    if (!input.land()) return GGML_STATUS_FAILED;
        }
        ggml_status status = tsg::graph_compute_offload(backend, graph, tag, offload);
#if defined(TSG_GGML_USE_METAL)
        t_stream_late = StreamLate{};
        if (streamed) owned_node_metal_flush(nullptr);   // a failed graph's open encoder
        const bool later = queued != nullptr && status == GGML_STATUS_SUCCESS;
        if (streamed && !tsg::metal_stream_end(/*wait =*/ !later, /*leave =*/ leaves) && status == GGML_STATUS_SUCCESS)
        {
            stream_failed();
            status = GGML_STATUS_FAILED;
        }
        if (streamed && later) *queued = true;
#endif
        // The last node's kernel may still run behind ggml's own work: wait for it before the outputs are read.
        if (offload.finish != nullptr && !offload.finish(offload.ctx) && status == GGML_STATUS_SUCCESS)
        {
            set_last_error("graph builder: one of TensorSharp's own Metal kernels failed on the device.");
            status = GGML_STATUS_FAILED;
        }
        return status;
    }

    // A wide program's power-of-two guard around a product its run takes on cuBLAS BF16 (scale x by 1/s, product, scale
    // by s: the q8_1 overflow guard a quantized product on ggml's kernels needs, MiniMax-H3's h3_mm): the product of x
    // itself, which is what the guarded one computes there exactly (BF16 keeps F32's exponent range, so the scales only
    // move exponents) without the two full-tensor passes. Null where the pattern or the route does not apply.
    ggml_tensor* int8rot_tokens(TsgGraph* g, ggml_tensor* x, bool swiglu, int group);
    bool dit_rows(const ggml_tensor* t);

    ggml_tensor* unguarded_wide_product(TsgGraph* g, ggml_tensor* product, float s)
    {
        // The rotated INT8 form (int8rot_product) rounds each token against its own peak, so a power-of-two guard moves the
        // peak and the result by exact powers of two: the product of x itself is the guarded one's bits.
        if (product != nullptr && product->op == GGML_OP_CUSTOM && s > 0.0f && std::isfinite(s)
            && tsg::h3_fused_params(product).kind == tsg::H3_FUSED_I8ROT_GEMM)
        {
            int exponent = 0;
            ggml_tensor* tokens = product->src[0];
            ggml_tensor* xs = tokens != nullptr ? tokens->src[0] : nullptr;
            if (std::frexp(s, &exponent) != 0.5f || xs == nullptr || xs->op != GGML_OP_SCALE || xs->src[0] == nullptr
                || tsg::h3_fused_params(tokens).f0 != 0.0f)
                return nullptr;
            float params[2] = { 0.0f, 0.0f };   // ggml_scale: scale, bias
            std::memcpy(params, xs->op_params, sizeof(params));
            ggml_tensor* x = xs->src[0];
            if (params[1] != 0.0f || params[0] * s != 1.0f || !dit_rows(x) || x->ne[0] != xs->ne[0] || x->ne[1] != xs->ne[1]) return nullptr;
            const auto* weight = static_cast<const tsg::Int8Rot*>(tsg::h3_fused_params(product).segments);
            return tsg::h3_int8rot_gemm_node(g->ctx, int8rot_tokens(g, x, false, weight->group), weight, x->ne[1]);
        }
#if defined(TSG_GGML_USE_METAL)
        // --diffusion-products int8 on ggml_metal (tsg_metal_w8a8.h): each token is rounded against its own peak, so a
        // power-of-two guard moves the peak and the result by exact powers of two and the product is the same without it.
        if (g->wide_token_products && g_backend_type == BACKEND_TYPE_METAL)
        {
            if (product == nullptr || product->op != GGML_OP_MUL_MAT || !(s > 0.0f) || !std::isfinite(s)) return nullptr;
            int exponent = 0;
            if (std::frexp(s, &exponent) != 0.5f) return nullptr;
            ggml_tensor* w = product->src[0];
            ggml_tensor* xs = product->src[1];
            if (w == nullptr || xs == nullptr || xs->op != GGML_OP_SCALE || xs->src[0] == nullptr) return nullptr;
            float params[2] = { 0.0f, 0.0f };
            std::memcpy(params, xs->op_params, sizeof(params));
            if (params[1] != 0.0f || params[0] * s != 1.0f) return nullptr;
            ggml_tensor* x = xs->src[0];
            if (!tsg::metal_wide_int8_enabled(graph_backend(g)) || !tsg::metal_wide_int8_takes(w, x, g->wide_routes.min_rows))
                return nullptr;
            return tsg_mul_mat(g->ctx, w, x);
        }
#endif
#if defined(TSG_GGML_USE_CUDA)
        if (!g->wide_token_products || !takes_dit_nodes(g) || g_backend_type != BACKEND_TYPE_CUDA) return nullptr;
        if (product == nullptr || product->op != GGML_OP_MUL_MAT || !(s > 0.0f) || !std::isfinite(s)) return nullptr;
        int exponent = 0;
        if (std::frexp(s, &exponent) != 0.5f) return nullptr;   // a power of two
        ggml_tensor* w = product->src[0];
        ggml_tensor* xs = product->src[1];
        if (w == nullptr || xs == nullptr || xs->op != GGML_OP_SCALE || xs->src[0] == nullptr) return nullptr;
        float params[2] = { 0.0f, 0.0f };   // ggml_scale: scale, bias
        std::memcpy(params, xs->op_params, sizeof(params));
        if (params[1] != 0.0f || params[0] * s != 1.0f) return nullptr;
        ggml_tensor* x = xs->src[0];
        // The routes the run will apply to this product (TSGgml_GraphRun hands dit_offload_compute the same ones).
        if (!tsg::h3_wide_quant_takes(w, x, g->wide_routes.min_rows > 0 ? &g->wide_routes : nullptr) || !ggml_is_contiguous(w)
            || x->nb[0] != sizeof(float))
            return nullptr;
        if (ggml_tensor* fused = wide_swiglu_product(g, w, x)) return fused;
        return tsg_mul_mat(g->ctx, w, x);
#else
        (void) g; (void) product; (void) s;
        return nullptr;
#endif
    }

    // A depthwise 2-D convolution of rows of channels x [C, W, H, N] (the IR's token layout) with ggml's depthwise kernel
    // [KW, KH, 1, C]: ggml_conv_2d_dw_direct on x viewed channels-innermost (CWHN: a permute, no copy) with the kernel laid
    // out channels-innermost too (a copy of KW * KH * C values, which ggml-cpu's and ggml-cuda's CWHN kernels index that
    // way), whose result comes back CWHN and, permuted to [C, OW, OH, N], is contiguous. A shape ggml's CWHN kernels do not
    // take (one channel, or one column: not "contiguous channels") runs the same convolution WHCN, through two copies.
    ggml_tensor* depthwise_conv_2d(ggml_context* ctx, ggml_tensor* x, ggml_tensor* k, int s0, int s1, int p0, int p1, int d0, int d1)
    {
        const std::int64_t C = x->ne[0], KW = k->ne[0], KH = k->ne[1];
        if (ggml_nelements(k) != KW * KH * C)
            throw std::runtime_error("graph builder: a depthwise conv kernel holds KW x KH values a channel");
        if (k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_F16)
            throw std::runtime_error("graph builder: a depthwise conv kernel is F32 or F16");
        if (x->type != GGML_TYPE_F32) throw std::runtime_error("graph builder: a depthwise conv reads F32 rows");
        if (!ggml_is_contiguous(x)) x = ggml_cont(ctx, x);
        if (!ggml_is_contiguous(k)) k = ggml_cont(ctx, k);
        ggml_tensor* xw = ggml_permute(ctx, x, 2, 0, 1, 3);                     // [W, H, C, N], channels innermost
        ggml_tensor* k4 = ggml_reshape_4d(ctx, k, KW, KH, 1, C);
        if (ggml_is_contiguous_channels(xw))
        {
            ggml_tensor* kc = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, k4, KW * KH, C)));   // [C, KW * KH]
            const std::size_t es = ggml_element_size(kc);
            // [KW, KH, 1, C] over that memory: ne2's stride (one element) is what makes it "CWHN" to ggml-cpu's check.
            ggml_tensor* kv = ggml_view_4d(ctx, kc, C, KW, KH, 1, C * es, C * KW * es, es, 0);
            ggml_tensor* r = ggml_conv_2d_dw_direct(ctx, ggml_permute(ctx, kv, 3, 0, 1, 2), xw, s0, s1, p0, p1, d0, d1);
            return ggml_permute(ctx, r, 1, 2, 0, 3);                            // [C, OW, OH, N], contiguous
        }
        ggml_tensor* r = ggml_conv_2d_dw_direct(ctx, k4, ggml_cont(ctx, xw), s0, s1, p0, p1, d0, d1);
        return ggml_cont(ctx, ggml_permute(ctx, r, 1, 2, 0, 3));
    }

    // A greedy head over x [vocab, rows] F32 (see GreedyHead): the candidates' ids and logits and each row's sum, kept for
    // the run's end; the program's node is a view of the ids (its output receives the resolved ids instead of its bytes).
    ggml_tensor* greedy_head(TsgGraph* g, ggml_tensor* x, ggml_tensor* mask)
    {
        if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[2] != 1 || x->ne[3] != 1 || x->ne[0] < 1)
            throw std::runtime_error("graph builder: a greedy head reads contiguous F32 rows [vocab, rows]");
        if (x->ne[0] > (std::int64_t{1} << 24))
            throw std::runtime_error("graph builder: a greedy head's ids are F32 values, exact below 2^24");
        if (mask != nullptr && (mask->type != GGML_TYPE_F32 || ggml_nelements(mask) != x->ne[0] || !ggml_is_contiguous(mask)))
            throw std::runtime_error("graph builder: a greedy head's mask is F32 [vocab]");
#if defined(TSG_GGML_USE_CUDA)
        static const bool device_reduction = [] {
            const char* option = std::getenv("TS_GGML_CUDA_GREEDY_REDUCE");
            return option != nullptr && std::strcmp(option, "1") == 0;
        }();
        if (device_reduction && g_backend_type == BACKEND_TYPE_CUDA && g->replayable &&
            g->host_moe.empty() && g->tp_partials.empty() && x->ne[0] >= kTopOneArgmaxColumns &&
            x->ne[1] >= 1 && x->ne[1] <= TSG_CUDA_GREEDY_MAX_ROWS)
        {
            auto& desc = g->inkling_descs.emplace_back();
            desc.kind = TSG_CUDA_GREEDY_HEAD;
            desc.cuda_compute = tsg_cuda_greedy_head_compute;
            ggml_tensor* args[] = {x, mask};
            ggml_tensor* out = ggml_custom_4d(g->ctx, GGML_TYPE_I32, tsg_cuda_greedy_head_slots(x->ne[0], x->ne[1]),
                1, 1, 1, args, mask == nullptr ? 1 : 2, tsg_dsv4_fused_cpu, 1, &desc);
            g->inkling_nodes++;
            return ggml_view_2d(g->ctx, out, 1, x->ne[1], sizeof(std::int32_t), 0);
        }
#endif
        GreedyHead h;
        h.vocab = x->ne[0];
        h.rows = x->ne[1];
        h.k = static_cast<int>(std::min<std::int64_t>(kGreedyCandidates, h.vocab));
        h.logits = x;
        // Suppressed tokens: the mask's -inf added (its -0 adds nothing, signed zeros included). The row's sum is the raw
        // logits' (the masked row always holds the mask's -inf), so a NaN or an infinity anywhere, a suppressed one
        // included, reads the row in full, where the mask is applied as the host applies it (assigned).
        ggml_tensor* picked = x;
        if (mask != nullptr)
        {
            h.mask = mask;
            picked = ggml_add(g->ctx, x, ggml_reshape_2d(g->ctx, mask, h.vocab, 1));
        }
#if defined(TSG_GGML_USE_METAL)
        // ggml-metal's top-k sorts the whole row: a vocabulary of 248,320 a row and step.
        if (g_backend_type == BACKEND_TYPE_METAL && !g->ranked && tsg::metal_top_k_takes(h.vocab, h.k) && g->host_moe.empty()
            && g->dit_regions == 0 && g->fast_convs == 0 && tsg::metal_graph_ops_available(graph_backend(g)))
            h.ids = owned_node(g, TSG_GRAPH_TOP_K, h.k, h.rows, 1, 1, { picked }, h.k, "a greedy head's candidates", GGML_TYPE_I32);
        else
#endif
        h.ids = ggml_top_k(g->ctx, picked, h.k);
        h.values = ggml_get_rows(g->ctx, ggml_reshape_3d(g->ctx, picked, 1, h.vocab, h.rows), h.ids);
        h.sums = ggml_sum_rows(g->ctx, x);
        h.result = ggml_view_2d(g->ctx, h.ids, 1, h.rows, h.ids->nb[1], 0);
        g->greedy.push_back(std::move(h));
        return g->greedy.back().result;
    }

    // The greedy head (if any) whose result `t` is or copies (the program's Cont of it).
    GreedyHead* greedy_head_of(TsgGraph* g, const ggml_tensor* t)
    {
        for (GreedyHead& h : g->greedy)
            if (t == h.result || (t->op == GGML_OP_CONT && t->src[0] == h.result)) return &h;
        return nullptr;
    }

    // The host's argmax of one row (TokenSampler.ArgmaxScalar): the first value no later value exceeds, so a leading NaN
    // is never replaced and later NaNs are never taken.
    std::int64_t host_row_argmax(const float* v, std::int64_t n)
    {
        std::int64_t best = 0;
        float best_value = v[0];
        for (std::int64_t i = 1; i < n; i++)
            if (v[i] > best_value)
            {
                best_value = v[i];
                best = i;
            }
        return best;
    }

    // The results a run downloads: outputs with a host target that are not kept on the device (a kept output goes on to the
    // next stage there, TSGgml_GraphHandOff), and the greedy heads. all: every output with a host target (the result
    // stage's size, which must hold the most a run can download whatever is kept).
    template <typename Read>
    void for_each_result(TsgGraph* g, Read read, bool all = false)
    {
        for (const Output& o : g->outputs)
            if (o.data != nullptr && (all || !o.kept)) read(o.tensor, o.data, o.bytes);
        for (GreedyHead& h : g->greedy)
            if (h.out != nullptr)
            {
                read(h.ids, h.host_ids.data(), h.host_ids.size() * sizeof(std::int32_t));
                read(h.values, h.host_values.data(), h.host_values.size() * sizeof(float));
                read(h.sums, h.host_sums.data(), h.host_sums.size() * sizeof(float));
            }
    }

    bool downloads_state(const Leaf& leaf)
    {
        return leaf.role == LEAF_STATE && leaf.uploaded && leaf.data != nullptr && leaf.tensor->buffer != nullptr;
    }

    void prepare_result_stage(TsgGraph* g)
    {
        if (g_backend_type != BACKEND_TYPE_CUDA || !g->replayable || !g->host_moe.empty() || !g->tp_partials.empty() ||
            g->dit_regions > 0 || g->wide_token_products)
            return;
        static const bool enabled = [] {
            const char* opt = std::getenv("TS_GGML_CUDA_PINNED_RESULTS");
            return opt != nullptr && std::strcmp(opt, "1") == 0;
        }();
        if (!enabled) return;
        // Keep the existing download order for graphs that copy leaf state back to the host as well.
        if (std::any_of(g->leaves.begin(), g->leaves.end(), downloads_state)) return;

        static constexpr std::size_t cap = 64 * 1024;
        std::size_t total = 0;
        for_each_result(g, [&total](const ggml_tensor*, void*, std::size_t bytes) {
            if (total <= cap) total = bytes <= cap - total ? total + bytes : cap + 1;
        }, true);
        if (total == 0 || total > cap) return;
        ggml_backend_dev_t dev = ggml_backend_get_device(graph_backend(g));
        ggml_backend_buffer_type_t host = dev != nullptr ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
        if (host == nullptr) return;
        BufferHandle stage(ggml_backend_buft_alloc_buffer(host, total));
        // ggml-cuda may return a pageable CPU buffer when host pinning is disabled or unavailable.
        if (stage.value == nullptr || ggml_backend_buffer_get_type(stage.value) != host) return;
        auto* base = static_cast<std::uint8_t*>(ggml_backend_buffer_get_base(stage.value));
        g->ephemeral.push_back(std::move(stage));
        g->result_stage = base;
    }

    // After a run (the device synchronized, the outputs downloaded): each I32 output to its F32 values, in place. The host
    // reads every output as F32 values (GraphProgram.Output); an I32 node's raw bytes there read as denormals, which is
    // how a draft chain's top-k ids (StandardDecoderModel.DraftChain) all came back as token 0. Exact below 2^24.
    void int_outputs_to_float(TsgGraph* g)
    {
        for (const Output& o : g->outputs)
        {
            if (!o.ints || o.data == nullptr) continue;
            auto* values = static_cast<float*>(o.data);
            const std::size_t n = o.bytes / sizeof(std::int32_t);
            for (std::size_t i = 0; i < n; i++)
            {
                std::int32_t id;
                std::memcpy(&id, values + i, sizeof id);
                values[i] = static_cast<float>(id);
            }
        }
    }

    // After a run (the device synchronized, the candidates downloaded): each greedy head's rows to their ids.
    void resolve_greedy_heads(TsgGraph* g, bool download)
    {
        for (GreedyHead& h : g->greedy)
        {
            if (h.out == nullptr) continue;
            h.host_mask.clear();   // this run's mask (an input), read only for a row read in full
            const std::size_t k = static_cast<std::size_t>(h.k), rows = static_cast<std::size_t>(h.rows);
            if (download)
            {
                ggml_backend_tensor_get(h.ids, h.host_ids.data(), 0, h.host_ids.size() * sizeof(std::int32_t));
                ggml_backend_tensor_get(h.values, h.host_values.data(), 0, h.host_values.size() * sizeof(float));
                ggml_backend_tensor_get(h.sums, h.host_sums.data(), 0, h.host_sums.size() * sizeof(float));
            }
            for (std::size_t r = 0; r < rows; r++)
            {
                const std::int32_t* ids = h.host_ids.data() + r * k;
                const float* values = h.host_values.data() + r * k;
                std::int64_t id = -1;
                if (std::isfinite(h.host_sums[r]))
                {
                    float best = values[0];
                    for (std::size_t c = 1; c < k; c++) best = std::max(best, values[c]);
                    std::size_t ties = 0;
                    for (std::size_t c = 0; c < k; c++)
                        if (values[c] == best)
                        {
                            ties++;
                            if (id < 0 || ids[c] < id) id = ids[c];
                        }
                    // Every candidate ties the largest: a logit of that value may lie outside them (unless they are the row).
                    if (ties == k && static_cast<std::int64_t>(k) < h.vocab) id = -1;
                }
                if (id < 0 || id >= h.vocab)
                {
                    h.row.resize(static_cast<std::size_t>(h.vocab));
                    ggml_backend_tensor_get(h.logits, h.row.data(), r * static_cast<std::size_t>(h.vocab) * sizeof(float),
                                            static_cast<std::size_t>(h.vocab) * sizeof(float));
                    if (h.mask != nullptr)
                    {
                        // TokenSampler's suppression: the suppressed logits set to -inf.
                        if (h.host_mask.empty())
                        {
                            h.host_mask.resize(static_cast<std::size_t>(h.vocab));
                            ggml_backend_tensor_get(h.mask, h.host_mask.data(), 0, h.host_mask.size() * sizeof(float));
                        }
                        for (std::size_t i = 0; i < h.row.size(); i++)
                            if (h.host_mask[i] == -INFINITY) h.row[i] = -INFINITY;
                    }
                    id = host_row_argmax(h.row.data(), h.vocab);
                    g_greedy_full_rows.fetch_add(1, std::memory_order_relaxed);
                }
                h.out[r] = static_cast<float>(id);
            }
        }
    }

    void byte_lookup_cpu(ggml_tensor* dst, int ith, int nth, void*)
    {
        const auto* words = static_cast<const std::uint32_t*>(dst->src[0]->data);
        const auto* table = static_cast<const float*>(dst->src[1]->data);
        auto* output = static_cast<float*>(dst->data);
        const auto count = ggml_nelements(dst);
        const auto first = count * ith / nth;
        const auto last = count * (ith + 1) / nth;
        for (auto i = first; i < last; ++i)
        {
            const auto byte = (words[i / 4] >> (8 * (i % 4))) & 255u;
            std::memcpy(output + i, table + byte, sizeof(float));
        }
    }

    ggml_tensor* build_op(TsgGraph* g, int op, const int* s, int ns, const std::int64_t* ip, int nip, const float* fp, int nfp)
    {
        ggml_context* ctx = g->ctx;
        auto src = [&](int i) -> ggml_tensor* { return i < ns ? node_at(g, s[i]) : nullptr; };
        auto need = [&](int count) { if (ns < count) throw std::runtime_error("graph builder: missing source operand"); };
        auto ipar = [&](int i, std::int64_t fallback) { return i < nip ? ip[i] : fallback; };
        auto fpar = [&](int i, float fallback) { return i < nfp ? fp[i] : fallback; };

        switch (op)
        {
        case OP_GET_ROWS: need(2); return ggml_get_rows(ctx, src(0), src(1));
        case OP_ADD:
            need(2);
#if defined(TSG_GGML_USE_CUDA)
            if (ggml_tensor* folded = fold_linear_add(g, src(0), src(1))) return folded;
            if (ggml_tensor* gated = fold_gated_residual(g, src(0), src(1))) return gated;
            // A row-invariant step's routed experts' weighted sum (row_invariant): its first ADD reads the first route's view
            // of the weighted product through an identity permute (a view, no kernel, no memory), which ggml-cuda's matcher
            // does not take (it wants the MUL, the routes' views and the ADDs in a row), so every such step sums the routes
            // as the chain does (expert_weighted_sum_head).
            if (row_invariant(g) && expert_weighted_sum_head(src(0), src(1)))
                return ggml_add(ctx, ggml_permute(ctx, src(0), 0, 1, 2, 3), src(1));
#endif
#if defined(TSG_GGML_USE_METAL)
            if (ggml_tensor* folded = fold_rows_add(g, src(0), src(1))) return folded;
#endif
            return ggml_add(ctx, src(0), src(1));
        case OP_SUB: need(2); return ggml_sub(ctx, src(0), src(1));
        case OP_MUL:
            need(2);
            // A square (both operands one node) as SQR on Vulkan: ggml-vulkan fuses a UNARY followed by a MUL of its result
            // (ggml_vk_can_fuse_unary_mul at d9fe7bf) and takes the MUL's other operand from memory; when that operand is the
            // unary's own result, which the fused kernel never writes, it multiplies by whatever that memory held (silu(x)^2
            // came out 0.3 off: NetworkGraphTests unary_squared). SQR computes the same products and fuses with nothing.
            if (g_backend_type == BACKEND_TYPE_VULKAN && s[0] == s[1]) return ggml_sqr(ctx, src(0));
            return ggml_mul(ctx, src(0), src(1));
        case OP_DIV: need(2); return ggml_div(ctx, src(0), src(1));
        case OP_SCALE:
            need(1);
            if (ggml_tensor* product = unguarded_wide_product(g, src(0), fpar(0, 1.0f))) return product;
            return ggml_scale(ctx, src(0), fpar(0, 1.0f));
        case OP_SCALE_BIAS: need(1); return ggml_scale_bias(ctx, src(0), fpar(0, 1.0f), fpar(1, 0.0f));
        case OP_RMS_NORM: need(1); return ggml_rms_norm(ctx, src(0), fpar(0, 1e-6f));
        case OP_NORM: need(1); return ggml_norm(ctx, src(0), fpar(0, 1e-6f));
        case OP_L2_NORM: need(1); return ggml_l2_norm(ctx, src(0), fpar(0, 1e-6f));
        case OP_GROUP_NORM: need(1); return ggml_group_norm(ctx, src(0), static_cast<int>(ipar(0, 32)), fpar(0, 1e-6f));
        case OP_MUL_MAT:
        {
            need(2);
            return weight_product(g, src(0), src(1), static_cast<int>(ipar(slots::mul_mat::IP_ACC_PRECISION, 0)),
                                  static_cast<int>(ipar(slots::mul_mat::IP_SRC_PRECISION, 0)));
        }
        case OP_MUL_MAT_ID: need(3); return experts_product(g, src(0), src(1), src(2));
        case OP_SILU: need(1); return ggml_silu(ctx, src(0));
        case OP_GELU:
        {
            need(1);
            // Exact (GraphOp.Gelu's Exact slot): the tanh equation in F32. ggml-cpu reads GELU from a half table (its input and
            // result rounded to F16), so there TensorSharp's kernel runs it; the GPU backends' kernels compute the equation.
            const bool exact = ipar(slots::gelu::IP_EXACT, slots::gelu::IP_EXACT_DEFAULT) != 0;
            if (exact && g_backend_type == BACKEND_TYPE_CPU && src(0)->type == GGML_TYPE_F32)
                return ggml_map_custom1(ctx, ggml_is_contiguous(src(0)) ? src(0) : ggml_cont(ctx, src(0)), exact_gelu_f32,
                    GGML_N_TASKS_MAX, nullptr);
#if defined(TSG_GGML_USE_CUDA)
            // The tensor-core linear's GELU epilogue writes F16 rows: not for an exact request.
            if (!exact)
                if (ggml_tensor* folded = fold_linear_gelu(g, src(0))) return folded;
#endif
#if defined(TSG_GGML_USE_METAL)
            if (!exact)
                if (ggml_tensor* folded = fold_rows_gelu(g, src(0))) return folded;
#endif
            return ggml_gelu(ctx, src(0));
        }
        case OP_GELU_QUICK: need(1); return ggml_gelu_quick(ctx, src(0));
        case OP_SIGMOID: need(1); return ggml_sigmoid(ctx, src(0));
        case OP_SOFTPLUS: need(1); return ggml_softplus(ctx, src(0));
        case OP_EXP: need(1); return ggml_exp(ctx, src(0));
        case OP_NEG: need(1); return ggml_neg(ctx, src(0));
        case OP_TANH: need(1); return ggml_tanh(ctx, src(0));
        case OP_RELU: need(1); return ggml_relu(ctx, src(0));
        case OP_SQR: need(1); return ggml_sqr(ctx, src(0));
        case OP_SQRT: need(1); return ggml_sqrt(ctx, src(0));
        case OP_SWIGLU_SPLIT:
        {
            need(2);
            ggml_tensor* gate = src(0);
            ggml_tensor* up = src(1);
#if defined(TSG_GGML_USE_CUDA)
            // silu(min(gate, L)) * clamp(up, -L, L) (the IR's clamped SwiGLU: two Clamps, then SwigluSplit) as ggml's
            // swiglu_clamp on ggml_cuda: the same arithmetic (fminf / fmaxf, then silu(gate) * up), and ggml-cuda fuses it with
            // the gate and up products it reads (one mat-vec launch for both, the activation applied in it). The other
            // backends keep the three ops (ggml-cpu's swiglu_clamp takes a scalar expf, its swiglu a vector one).
            if (g_backend_type == BACKEND_TYPE_CUDA && gate->op == GGML_OP_CLAMP && up->op == GGML_OP_CLAMP)
            {
                float gl[2], ul[2];
                std::memcpy(gl, gate->op_params, sizeof(gl));
                std::memcpy(ul, up->op_params, sizeof(ul));
                ggml_tensor* g0 = gate->src[0];
                ggml_tensor* u0 = up->src[0];
                if (std::isinf(gl[0]) && gl[0] < 0.0f && gl[1] > 0.0f && std::isfinite(gl[1]) && ul[1] == gl[1] && ul[0] == -gl[1]
                    && g0->type == GGML_TYPE_F32 && u0->type == GGML_TYPE_F32 && ggml_are_same_shape(g0, u0)
                    && ggml_is_contiguous_1(g0) && ggml_is_contiguous_1(u0))
                    return ggml_swiglu_clamp(ctx, g0, u0, gl[1]);
            }
            if (ggml_tensor* r = int4_gated_product(g, gate, up)) return r;
#endif
            return ggml_swiglu_split(ctx, gate, up);
        }
        case OP_GEGLU_SPLIT: need(2); return ggml_geglu_split(ctx, src(0), src(1));
        case OP_RESHAPE:
        {
            need(1);
            // A reshape that does not keep the element count is the caller's shape bug: refuse it as the graph builder's error
            // (the caller's exception names it) instead of ggml's assert ending the process.
            if (nip >= 1 && nip <= 4)
            {
                std::int64_t count = 1;
                std::string extents;
                for (int i = 0; i < nip; i++)
                {
                    count *= ip[i];
                    extents += (i > 0 ? " x " : "") + std::to_string(ip[i]);
                }
                if (count != ggml_nelements(src(0)))
                    throw std::runtime_error("graph builder: a reshape of " + std::to_string(ggml_nelements(src(0))) + " elements ["
                        + std::to_string(src(0)->ne[0]) + ", " + std::to_string(src(0)->ne[1]) + ", " + std::to_string(src(0)->ne[2]) + ", "
                        + std::to_string(src(0)->ne[3]) + "] to " + extents + " (" + std::to_string(count) + ")");
            }
            // Values the IR knows as packed may be a strided view here: OP_TOP_K's picks for several rows, the first columns of
            // their argsort. ggml's reshape would end the process.
            ggml_tensor* x = ggml_is_contiguous(src(0)) ? src(0) : ggml_cont(ctx, src(0));
            switch (nip)
            {
            case 1: return ggml_reshape_1d(ctx, x, ip[0]);
            case 2: return ggml_reshape_2d(ctx, x, ip[0], ip[1]);
            case 3: return ggml_reshape_3d(ctx, x, ip[0], ip[1], ip[2]);
            case 4: return ggml_reshape_4d(ctx, x, ip[0], ip[1], ip[2], ip[3]);
            default: throw std::runtime_error("graph builder: reshape needs 1-4 extents");
            }
        }
        case OP_VIEW:
        {
            need(1);
            namespace v = slots::view;   // the schema requires every slot (rank, four extents, three strides, the offset)
            const std::size_t off = static_cast<std::size_t>(ip[v::IP_OFFSET]);
            const std::int64_t ne0 = ip[v::IP_NE_0], ne1 = ip[v::IP_NE_1], ne2 = ip[v::IP_NE_2], ne3 = ip[v::IP_NE_3];
            const std::size_t nb1 = static_cast<std::size_t>(ip[v::IP_NB_1]), nb2 = static_cast<std::size_t>(ip[v::IP_NB_2]),
                              nb3 = static_cast<std::size_t>(ip[v::IP_NB_3]);
            switch (ip[v::IP_RANK])
            {
            case 1: return ggml_view_1d(ctx, src(0), ne0, off);
            case 2: return ggml_view_2d(ctx, src(0), ne0, ne1, nb1, off);
            case 3: return ggml_view_3d(ctx, src(0), ne0, ne1, ne2, nb1, nb2, off);
            case 4: return ggml_view_4d(ctx, src(0), ne0, ne1, ne2, ne3, nb1, nb2, nb3, off);
            default: throw std::runtime_error("graph builder: view rank must be 1-4");
            }
        }
        case OP_PERMUTE:
            need(1);
            return ggml_permute(ctx, src(0), static_cast<int>(ipar(0, 0)), static_cast<int>(ipar(1, 1)),
                                static_cast<int>(ipar(2, 2)), static_cast<int>(ipar(3, 3)));
        case OP_TRANSPOSE: need(1); return ggml_transpose(ctx, src(0));
        case OP_CONT: need(1); return ggml_cont(ctx, src(0));
        case OP_CAST: need(1); return ggml_cast(ctx, src(0), static_cast<ggml_type>(ipar(0, GGML_TYPE_F32)));
        case OP_CPY: need(2); return copy_into(g, src(0), src(1));
        case OP_SET_ROWS: need(3); return ggml_set_rows(ctx, src(0), src(1), src(2));
        case OP_ROPE_EXT:
        {
            need(2);
            namespace r = slots::rope_ext;
            return ggml_rope_ext(ctx, src(r::SRC_X), src(r::SRC_POSITIONS), src(r::SRC_FREQ_FACTORS),
                                 static_cast<int>(ip[r::IP_N_DIMS]), static_cast<int>(ip[r::IP_MODE]), static_cast<int>(ip[r::IP_N_CTX_ORIG]),
                                 fp[r::FP_FREQ_BASE], fp[r::FP_FREQ_SCALE], fp[r::FP_EXT_FACTOR], fp[r::FP_ATTN_FACTOR],
                                 fp[r::FP_BETA_FAST], fp[r::FP_BETA_SLOW]);
        }
        case OP_MOE_HOST: return build_host_experts(g, s, ns, ip, nip, fp, nfp);
        case OP_ALLREDUCE:
        {
            // The node is its (contiguous F32) partial: the reduction happens between graph segments, in place.
            need(1);
            ggml_tensor* t = src(0);
            if (t->type != GGML_TYPE_F32) t = ggml_cast(ctx, t, GGML_TYPE_F32);
            // A segment ends on a node: a rank whose partial is a seam's output alone (a host-served layer's zeros beside no shared
            // expert) has only a leaf.
            else if (!ggml_is_contiguous(t) || t->op == GGML_OP_NONE) t = ggml_cont(ctx, t);
            g->tp_partials.push_back(t);
            // How the partials are laid out (a gather's shares, a broadcast's root), when the program says.
            namespace a = slots::all_reduce;
            tsg::TpExchangeLayout layout;
            layout.width = ipar(a::IP_SHARE_WIDTH, a::IP_SHARE_WIDTH_DEFAULT);
            layout.groups = ipar(a::IP_SHARE_GROUPS, a::IP_SHARE_GROUPS_DEFAULT);
            layout.degree = static_cast<int>(ipar(a::IP_SHARE_DEGREE, a::IP_SHARE_DEGREE_DEFAULT));
            layout.rank = static_cast<int>(ipar(a::IP_SHARE_RANK, a::IP_SHARE_RANK_DEFAULT));
            layout.root = static_cast<int>(ipar(a::IP_ROOT, a::IP_ROOT_DEFAULT));
            g->tp_layouts.push_back(layout);
            return t;
        }
        case OP_ROPE_MULTI:
        {
            need(2);
            namespace r = slots::rope_multi;
            int sections[GGML_MROPE_SECTIONS] = {};
            for (int i = 0; i < GGML_MROPE_SECTIONS && i < 4; i++)
                sections[i] = static_cast<int>(ipar(r::IP_SECTION_0 + i, r::IP_SECTION_3_DEFAULT));
            return ggml_rope_multi(ctx, src(r::SRC_X), src(r::SRC_POSITIONS), src(r::SRC_FREQ_FACTORS),
                                   static_cast<int>(ip[r::IP_N_DIMS]), sections, static_cast<int>(ip[r::IP_MODE]),
                                   static_cast<int>(ip[r::IP_N_CTX_ORIG]), fp[r::FP_FREQ_BASE], fp[r::FP_FREQ_SCALE],
                                   fp[r::FP_EXT_FACTOR], fp[r::FP_ATTN_FACTOR], fp[r::FP_BETA_FAST], fp[r::FP_BETA_SLOW]);
        }
        case OP_FLASH_ATTN_EXT:
        {
            need(3);
            namespace a = slots::flash_attn_ext;
            // The sinks are optional. KV_MAX > 0 bounds every mask row's finite entries (a selection's width): decode and
            // verify rows then attend only those (ggml's sparse path, a one-row kernel); a prompt chunk over a wide window
            // does on TensorSharp's kernels, else densely.
            std::int64_t width = ipar(a::IP_KV_MAX, a::IP_KV_MAX_DEFAULT);
            const float scale = fpar(a::FP_SCALE, a::FP_SCALE_DEFAULT);
            ggml_tensor* q = src(a::SRC_Q);
            ggml_tensor* k = src(a::SRC_K);
            ggml_tensor* v = src(a::SRC_V);
            ggml_tensor* mask = src(a::SRC_MASK);
            ggml_tensor* sinks = src(a::SRC_SINKS);
            const float max_bias = fpar(a::FP_MAX_BIAS, a::FP_MAX_BIAS_DEFAULT);
            const float softcap = fpar(a::FP_SOFTCAP, a::FP_SOFTCAP_DEFAULT);
            const std::int64_t precision_param = ipar(a::IP_ACC_PRECISION, a::IP_ACC_PRECISION_DEFAULT);
            const bool exact_f32 = precision_param == kExactF32Attention;
            const bool tensor_cores = precision_param == kTensorCoreAttention;
            const auto precision = static_cast<ggml_prec>(exact_f32 || tensor_cores ? GGML_PREC_F32 : precision_param);
#if defined(TSG_GGML_USE_CUDA)
            if (tensor_cores && width <= 0 && mask == nullptr && sinks == nullptr && max_bias == 0 && softcap == 0)
                if (ggml_tensor* tc = try_tensor_core_attention(g, q, k, v, scale))
                    return tc;
#endif
#if defined(TSG_GGML_USE_CUDA)
            if (width > 0 && sinks == nullptr && max_bias == 0 && softcap == 0 && ipar(a::IP_BAND, a::IP_BAND_DEFAULT) == 0)
                if (ggml_tensor* sel = try_cuda_qsa_selected_attention(g, q, k, v, mask, scale, precision, width))
                    return sel;
#endif
#if defined(TSG_GGML_USE_METAL)
            if (mask != nullptr && sinks == nullptr && max_bias == 0.0f && softcap == 0.0f && !exact_f32)
                if (ggml_tensor* prompt = try_prompt_attention(g, q, k, v, mask, scale))
                    return prompt;
#endif
            if (width > 0 && sinks == nullptr && q->ne[1] > 16)
            {
                bool keep_width = false;
#if defined(TSG_GGML_USE_CUDA)
                if (max_bias == 0 && softcap == 0)
                    keep_width = cuda_qsa_attention_hint(q, k, v, mask, width);
#endif
                if (ggml_tensor* sel = try_selected_attention(g, q, k, v, mask, scale, width))
                    return sel;
                if (!keep_width) width = 0;
            }
            // GraphAttentionPrecision.ExactF32 (kExactF32Attention): TensorSharp's F32 attention where it has one, else F32
            // accumulation.
            if (exact_f32)
            {
                if (max_bias == 0.0f && softcap == 0.0f)
                    if (ggml_tensor* exact = try_exact_f32_attention(g, q, k, v, mask, sinks, scale, width))
                        return exact;
            }
            // One attention of queries qr under mask mr (ggml's, with the operands a one-row step reads).
            const auto attend = [&](ggml_tensor* qr, ggml_tensor* mr)
            {
                ggml_tensor* kr = k;
                ggml_tensor* vr = v;
#if defined(TSG_GGML_USE_CUDA)
                // Upstream v1.1.1 selects stride-aware MMA for masked GQA at d=256 and ratio >4
                // even below 8192 keys. Drop the provisional KV copies only once the actual attention
                // operands establish the dispatcher conditions, including alignment of the views.
                static const bool force_kv_copy = [] {
                    const char* option = std::getenv("TS_KV_FATTN_COPY");
                    return option != nullptr && std::strcmp(option, "force") == 0;
                }();
                const auto kv_view = [](ggml_tensor* tensor) {
                    return tensor->op == GGML_OP_CONT && std::strcmp(ggml_get_name(tensor), "tsg_kv_window_copy") == 0
                        ? tensor->src[0] : tensor;
                };
                if (g_backend_type == BACKEND_TYPE_CUDA && !force_kv_copy && width <= 0 &&
                    max_bias == 0.0f && qr->ne[0] == 256 && qr->ne[1] == 1 && qr->ne[3] == 1 &&
                    k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 && k->ne[0] == 256 && v->ne[0] == 256 &&
                    k->ne[1] == v->ne[1] && k->ne[1] % kFlashAttnKvStride == 0 && k->ne[2] == v->ne[2] &&
                    qr->ne[2] > 4 * k->ne[2] && mr != nullptr && mr->type == GGML_TYPE_F16 && mr->ne[2] == 1)
                {
                    ggml_tensor* raw_k = kv_view(kr);
                    ggml_tensor* raw_v = kv_view(vr);
                    const auto aligned = [](const ggml_tensor* tensor) {
                        return tensor->nb[1] % 16 == 0 && tensor->nb[2] % 16 == 0 && tensor->nb[3] % 16 == 0;
                    };
                    if ((raw_k != kr || raw_v != vr) && aligned(qr) && aligned(raw_k) && aligned(raw_v) && aligned(mr))
                    {
                        kr = raw_k;
                        vr = raw_v;
                    }
                }
#endif
                ggml_tensor* fa = flash_attn_ext_guarded(ctx, "graph builder", qr, kr, vr, mr,
                                                         scale, max_bias, softcap, sinks, precision);
                if (width > 0 && fa->op == GGML_OP_FLASH_ATTN_EXT)
                    ggml_flash_attn_ext_set_n_kv_max(fa, static_cast<std::int32_t>(width));
                return fa;
            };
            // A row-invariant step's query rows (row_invariant): each row its own one-row attention over the keys the one-row
            // step at its position reads (the op's RowBucket and RowBand say which: AttentionRowViews), as that step attends;
            // ggml-cuda's tiles and key splits follow the query rows and the keys. The rows [dv, heads, 1] joined in order.
            if (row_invariant(g) && decode_size(q->ne[1]) && q->ne[3] == 1 && mask != nullptr && mask->ne[1] >= q->ne[1]
                && mask->ne[2] == 1 && mask->ne[3] == 1 && ipar(a::IP_ROWS_KIND, a::IP_ROWS_KIND_DEFAULT) != kPromptChunkRows)
            {
                ggml_tensor* q0 = ggml_view_4d(ctx, q, q->ne[0], 1, q->ne[2], q->ne[3], q->nb[1], q->nb[2], q->nb[3], 0);
                ggml_tensor* m0 = ggml_view_4d(ctx, mask, mask->ne[0], 1, 1, 1, mask->nb[1], mask->nb[2], mask->nb[3], 0);
#if defined(TSG_GGML_USE_CUDA)
                // One node that runs the rows' one-row attentions (tsg_rowinv.h): the one-row attention over row 0 is its
                // prototype, never built.
                if (ggml_tensor* proto = attend(q0, m0); inkling_backend() != nullptr && proto->type == GGML_TYPE_F32
                    && tsg_rowinv_attention::supported(graph_backend(g), proto))
                {
                    // How the rows' one-row steps read their keys (GraphOp FlashAttnExt RowBucket, RowBand: AttentionRowViews).
                    g->rowinv_attentions.push_back({ proto, q->ne[1], std::max<std::int64_t>(ipar(a::IP_ROW_BUCKET, a::IP_ROW_BUCKET_DEFAULT), 0),
                                                     std::max<std::int64_t>(ipar(a::IP_ROW_BAND, a::IP_ROW_BAND_DEFAULT), 0) });
                    const std::int64_t row_floats = proto->ne[0] * proto->ne[1];
                    const std::int64_t extra_rows = static_cast<std::int64_t>(
                        (tsg_rowinv_attention::extra_bytes(graph_backend(g), proto) + row_floats * sizeof(float) - 1) / (row_floats * sizeof(float)));
                    const std::int64_t result_rows = tsg_rowinv_attention::result_rows(g->rowinv_attentions.back(), proto->src[1]->ne[1]);
                    ggml_tensor* node = inkling_node(g, tsg_rowinv_attention::kind, GGML_TYPE_F32, proto->ne[0], proto->ne[1],
                                                     result_rows + extra_rows, 1, { q, proto->src[1], proto->src[2], mask, proto->src[4] });
                    g->inkling_descs.back().cuda_compute = tsg_rowinv_attention::compute;
                    g->inkling_descs.back().object = &g->rowinv_attentions.back();
                    return ggml_view_3d(ctx, node, proto->ne[0], proto->ne[1], q->ne[1], node->nb[1], node->nb[2], 0);
                }
#endif
                // Otherwise (an attention ggml-cuda runs explicitly) each row its own attention node, where the graph has
                // room for them.
                if (ggml_get_mem_size(ctx) - ggml_used_mem(ctx) < static_cast<std::size_t>(q->ne[1]) * 24 * ggml_tensor_overhead())
                    return attend(q, mask);
                ggml_tensor* out = nullptr;
                for (std::int64_t r = 0; r < q->ne[1]; ++r)
                {
                    ggml_tensor* qr = ggml_view_4d(ctx, q, q->ne[0], 1, q->ne[2], q->ne[3], q->nb[1], q->nb[2], q->nb[3],
                                                   static_cast<std::size_t>(r) * q->nb[1]);
                    ggml_tensor* mr = ggml_view_4d(ctx, mask, mask->ne[0], 1, 1, 1, mask->nb[1], mask->nb[2], mask->nb[3],
                                                   static_cast<std::size_t>(r) * mask->nb[1]);
                    ggml_tensor* fa = attend(qr, mr);
                    out = out == nullptr ? fa : ggml_concat(ctx, out, fa, 2);
                }
                return out;
            }
#if defined(TSG_GGML_USE_METAL)
            if (mask == nullptr && width <= 0 && sinks == nullptr && max_bias == 0.0f && softcap == 0.0f && !exact_f32)
                if (ggml_tensor* full = try_full_attention(g, q, k, v, scale))
                    return full;
            // Query heads that share a key/value head, over a cache long enough: together on TensorSharp's kernel.
            if (g_backend_type == BACKEND_TYPE_METAL && width <= 0 && sinks == nullptr && max_bias == 0.0f && softcap == 0.0f && !exact_f32
                && !tensor_cores && !g->ranked && g->dit_regions == 0 && g->fast_convs == 0 && q->ne[1] >= kGqaAttentionTokens && k->ne[1] >= kGqaAttentionCells && tsg::metal_gqa_attention_takes(q, k, v, mask)
                && tsg::metal_gqa_attention_available(graph_backend(g)))
            {
                ggml_tensor* out = owned_node(g, TSG_GRAPH_GQA_ATTENTION, q->ne[0], q->ne[2], q->ne[1], 1, { q, k, v, mask }, 0,
                                              "grouped-query attention");
                g->owned_descs.back().f0 = scale;
                return out;
            }
#endif
            return attend(q, mask);
        }
        case OP_SOFT_MAX_EXT:
        {
            need(1);
            ggml_tensor* t = ggml_soft_max_ext(ctx, src(0), src(1), fpar(0, 1.0f), fpar(1, 0.0f));
            // Per-plane sinks: one more logit in every row's softmax (Inkling 2's zero sink, as ggml-metal, -cpu, -cuda and
            // -vulkan take it on soft_max: no column joined to the scores and copied back out).
            if (ggml_tensor* sinks = src(slots::soft_max_ext::SRC_SINKS)) ggml_soft_max_add_sinks(t, sinks);
            return t;
        }
        case OP_ARGSORT: need(1); return ggml_argsort(ctx, src(0), ipar(0, 0) == 0 ? GGML_SORT_ORDER_ASC : GGML_SORT_ORDER_DESC);
        // Descending, as the IR defines it (ggml_top_k's are in no particular order): a route's position is its rank
        // to the host seams' route-tail skip, and argsort + view is the chain ggml-metal's top-k MoE fusion matches.
        // ip[1] = 1: a greedy head (GreedyHead), its ids read back as F32 values.
        case OP_TOP_K:
        {
            need(1);
            if (ipar(1, 0) == 1) return greedy_head(g, src(0), ns > 1 ? src(1) : nullptr);
            ggml_tensor* x = src(0);
            const int k = static_cast<int>(ipar(0, 1));
            // One pick over a wide row (a block drafter's draft over the vocabulary): the row's argmax is the descending
            // argsort's first column, without sorting the row (the CUDA executor's TopK takes the same pick for k = 1 on a row
            // this wide). Narrow rows (routers) keep the argsort chain the MoE fusions match.
            if (k == 1 && x->ne[0] > kTopOneArgmaxColumns && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x)
                && x->ne[2] == 1 && x->ne[3] == 1)
                return ggml_reshape_2d(ctx, ggml_argmax(ctx, x), 1, x->ne[1]);
#if defined(TSG_GGML_USE_CUDA)
            // Wide rows, more than one: ggml-cuda's argsort takes CUB's segmented sort there, which reads a count back to the
            // host and so waits for the device in the middle of the graph (a pipelined prompt's stages then run one after
            // another). TensorSharp's top-k (TSG_GRAPH_TOP_K) keeps it on the device, in the stable descending order.
            if (g_backend_type == BACKEND_TYPE_CUDA && inkling_backend() != nullptr && x->type == GGML_TYPE_F32
                && ggml_is_contiguous(x) && x->ne[0] > 1024 && ggml_nrows(x) > 1 && k <= TSG_TOP_K_MAX && k <= x->ne[0])
            {
                const int parts = tsg_top_k_parts(x->ne[0], k);
                if (parts == 1 || x->ne[2] != 1 || x->ne[3] != 1)
                    return owned_node(g, TSG_GRAPH_TOP_K, k, x->ne[1], x->ne[2], x->ne[3], { x }, k, "a wide top-k", GGML_TYPE_I32);
                ggml_tensor* top = owned_node(g, TSG_GRAPH_TOP_K, k, x->ne[1] * (1 + parts), 1, 1, { x }, k, "a vocabulary's top-k", GGML_TYPE_I32);
                g->owned_descs.back().i1 = parts;
                return ggml_view_2d(ctx, top, k, x->ne[1], top->nb[1], 0);
            }
#endif
#if defined(TSG_GGML_USE_METAL)
            // ggml-metal sorts the whole of every row.
            if (g_backend_type == BACKEND_TYPE_METAL && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x)
                && tsg::metal_top_k_takes(x->ne[0], k) && !g->ranked && g->host_moe.empty() && g->dit_regions == 0 && g->fast_convs == 0
                && tsg::metal_graph_ops_available(graph_backend(g)))
                return owned_node(g, TSG_GRAPH_TOP_K, k, x->ne[1], x->ne[2], x->ne[3], { x }, k, "a wide top-k", GGML_TYPE_I32);
#endif
            return ggml_argsort_top_k(ctx, x, k);
        }
        case OP_SUM_ROWS: need(1); return ggml_sum_rows(ctx, src(0));
        case OP_LIGHTNING_INDEXER:
        {
            need(4);
#if defined(TSG_GGML_USE_CUDA)
            if (ggml_tensor* score = try_cuda_qsa_index_scores(g, src(0), src(1), src(2), src(3)))
                return score;
            if (ggml_tensor* score = try_cuda_prefill_index_bf16(g, src(0), src(1), src(2), src(3)))
                return score;
#endif
            ggml_tensor* li = ggml_lightning_indexer(ctx, src(0), src(1), src(2), src(3));
            ggml_backend_t backend = graph_backend(g);
            if (backend != nullptr && !ggml_backend_supports_op(backend, li))
                return lightning_indexer_explicit(ctx, src(0), src(1), src(2), src(3), row_invariant(g));
            // A row-invariant step's tokens (row_invariant): ggml-cuda scores 4 heads of 128 a token at a time (its vector
            // kernel) below 8 tokens and 8 tokens at a time from 8 (its tile kernel, which shares the keys across them and
            // rounds a token otherwise; v1.4.0 lightning-indexer.cu, LIGHTNING_INDEXER_TILE_TOKENS): such a step scores its
            // tokens 7 at a time, each as its one-row step does.
            ggml_tensor *q = src(0), *w = src(2), *m = src(3);
            constexpr std::int64_t kIndexerTokenRows = 7;
            if (row_invariant(g) && g_backend_type == BACKEND_TYPE_CUDA && q->ne[0] == 128 && q->ne[1] == 4
                && q->ne[2] > kIndexerTokenRows && decode_size(q->ne[2]) && m != nullptr && m->ne[1] == q->ne[2])
            {
                ggml_tensor* out = nullptr;
                for (std::int64_t t = 0; t < q->ne[2]; t += kIndexerTokenRows)
                {
                    const std::int64_t n = std::min(kIndexerTokenRows, q->ne[2] - t);
                    ggml_tensor* qt = ggml_view_4d(ctx, q, q->ne[0], q->ne[1], n, q->ne[3], q->nb[1], q->nb[2], q->nb[3],
                                                   static_cast<std::size_t>(t) * q->nb[2]);
                    ggml_tensor* wt = ggml_cont(ctx, ggml_view_4d(ctx, w, w->ne[0], n, w->ne[2], w->ne[3], w->nb[1], w->nb[2],
                                                                  w->nb[3], static_cast<std::size_t>(t) * w->nb[1]));
                    ggml_tensor* mt = ggml_cont(ctx, ggml_view_4d(ctx, m, m->ne[0], n, m->ne[2], m->ne[3], m->nb[1], m->nb[2],
                                                                  m->nb[3], static_cast<std::size_t>(t) * m->nb[1]));
                    ggml_tensor* part = ggml_lightning_indexer(ctx, ggml_is_contiguous(qt) ? qt : ggml_cont(ctx, qt), src(1), wt, mt);
                    out = out == nullptr ? part : ggml_concat(ctx, out, part, 1);
                }
                return out;
            }
            return li;
        }
        case OP_TOP_K_MASK:
        {
            // The optional operands follow in order, each present when its flag is set.
            need(2);
            int at = 2;
            ggml_tensor* score = ipar(0, 0) != 0 ? src(at++) : nullptr;
            ggml_tensor* blocks = ipar(1, 0) != 0 ? src(at++) : nullptr;
            ggml_tensor* extra = ipar(2, 0) != 0 ? src(at++) : nullptr;
            if (at > ns) throw std::runtime_error("graph builder: top_k_mask is missing an optional operand");
            // The mask reads its picks as a set: a descending argsort's leading columns (OP_TOP_K's lowering) become
            // ggml_top_k's, in no particular order, where the backend runs it. llama.cpp selects QSA blocks so; ggml-cuda's
            // top-k (radix or bitonic) replaces a full sort of every row (cub's radix sort: 0.41 ms a token for Qwen4-35B-A3B
            // at 16K on an A5000). A tie may keep another of the tied blocks.
            ggml_tensor* picks = src(1);
            if (picks->op == GGML_OP_VIEW && picks->view_offs == 0 && picks->src[0] != nullptr && picks->src[0]->op == GGML_OP_ARGSORT
                && ggml_get_op_params_i32(picks->src[0], 0) == GGML_SORT_ORDER_DESC && picks->ne[2] == 1 && picks->ne[3] == 1)
            {
                ggml_tensor* top = ggml_top_k(ctx, picks->src[0]->src[0], static_cast<int>(picks->ne[0]));
                ggml_backend_t backend = graph_backend(g);
                if (top_k_mask_unordered_picks() && backend != nullptr && ggml_backend_supports_op(backend, top)) picks = top;
            }
            // A backend that declines the mask over strided picks (ggml-vulkan: OP_TOP_K's argsort view) ran it on the CPU
            // across the backend boundary, where a prompt chunk's rows after the first kept other cells than the managed lane
            // (DeepSeek V4.1's own chunking spread 6.4e-2 against 9.0e-3; its RowPicks copies them for that family). Copied
            // contiguous on the device that sorted them, the picks and the mask stay there.
            if (!ggml_is_contiguous(picks))
                if (ggml_backend_t backend = graph_backend(g);
                    backend != nullptr && !ggml_backend_supports_op(backend, ggml_top_k_mask(ctx, src(0), picks, score, blocks, extra)))
                    picks = ggml_cont(ctx, picks);
            return ggml_top_k_mask(ctx, src(0), picks, score, blocks, extra);
        }
        case OP_BYTE_LOOKUP:
        {
            need(2);
            ggml_tensor* packed = src(0);
            ggml_tensor* table = src(1);
            namespace b = slots::byte_lookup;
            const auto width = ipar(b::IP_WIDTH, 0);
            const auto rows = ipar(b::IP_ROWS, 0);
            if (width <= 0 || rows <= 0 || width > INT_MAX / rows || packed->type != GGML_TYPE_I32
                || table->type != GGML_TYPE_F32 || ggml_nelements(table) != 256
                || ggml_nelements(packed) != (width * rows + 3) / 4)
                throw std::runtime_error("graph builder: ByteLookup requires packed I32 bytes and 256 F32 values for its output shape");
            if (!ggml_is_contiguous(packed)) packed = ggml_cont(ctx, packed);
            if (!ggml_is_contiguous(table)) table = ggml_cont(ctx, table);
            ggml_tensor* inputs[] = { packed, table };
            void* userdata = nullptr;
#if defined(TSG_GGML_USE_CUDA)
            if (g_backend_type == BACKEND_TYPE_CUDA && inkling_backend() != nullptr)
            {
                auto& desc = g->inkling_descs.emplace_back();
                desc.cuda_compute = tsg_cuda_byte_lookup;
                userdata = &desc;
                ++g->inkling_nodes;
                g->uses_cuda_byte_lookup = true;
            }
#endif
            if (userdata == nullptr && g_backend_type != BACKEND_TYPE_CPU)
                throw std::runtime_error("graph builder: ByteLookup requires the GGML CUDA or CPU backend");
            return ggml_custom_4d(ctx, GGML_TYPE_F32, width, rows, 1, 1, inputs, 2,
                                  byte_lookup_cpu, GGML_N_TASKS_MAX, userdata);
        }
        case OP_SSM_CONV: need(2); return ssm_conv_any(ctx, src(0), src(1));
        case OP_GATED_DELTA_NET:
            need(6);
            if (ns == 7 && ipar(0, 1) == 0)
            {
                // A verify window that leaves the live state as it was: the result's state is nobody's, and the rows' q, k, v, gates
                // and betas are saved, planes of ip[1] rows one after another, for the commit to step the kept rows again.
                ggml_tensor* saved = src(6);
                std::size_t at = 0;
                for (int i = 0; i < 5; i++)
                {
                    ggml_tensor* from = src(i);   // [width, heads, rows, 1]
                    const std::size_t head = static_cast<std::size_t>(from->ne[0]) * sizeof(float), row = head * static_cast<std::size_t>(from->ne[1]);
                    if (from->ne[2] > ipar(1, 1) || from->ne[3] != 1 || at + row * static_cast<std::size_t>(ipar(1, 1)) > ggml_nbytes(saved))
                        throw std::runtime_error("graph builder: a delta-net window's rows do not fit the planes that save them");
                    g->effects.push_back(ggml_cpy(ctx, from, ggml_view_3d(ctx, saved, from->ne[0], from->ne[1], from->ne[2], head, row, at)));
                    g->order.emplace_back(0, static_cast<int>(g->effects.size()) - 1);
                    at += row * static_cast<std::size_t>(ipar(1, 1));
                }
                return ggml_gated_delta_net_ext(ctx, src(0), src(1), src(2), src(3), src(4), src(5), nullptr, nullptr, nullptr, nullptr, false);
            }
            // The extended upstream API fixes the number of snapshots at one.
            // Preserve the legacy entry point only for graphs requesting other counts.
            if (ipar(0, 1) == 1)
                return ggml_gated_delta_net_ext(ctx, src(0), src(1), src(2), src(3), src(4), src(5),
                                               nullptr, nullptr, nullptr, nullptr, false);
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#elif defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable: 4996)
#endif
            return ggml_gated_delta_net(ctx, src(0), src(1), src(2), src(3), src(4), src(5), ipar(0, 1));
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif
        case OP_CONCAT: need(2); return ggml_concat(ctx, src(0), src(1), static_cast<int>(ipar(0, 0)));
        case OP_CLAMP: need(1); return ggml_clamp(ctx, src(0), fpar(0, -INFINITY), fpar(1, INFINITY));
        case OP_REPEAT: need(2); return ggml_repeat(ctx, src(0), src(1));
        case OP_PAD:
            need(1);
            return ggml_pad(ctx, src(0), static_cast<int>(ipar(0, 0)), static_cast<int>(ipar(1, 0)),
                            static_cast<int>(ipar(2, 0)), static_cast<int>(ipar(3, 0)));
        case OP_MEAN: need(1); return ggml_mean(ctx, src(0));
        case OP_CONV_2D:
        {
            // ggml_conv_2d's im2col and one product (the lowering MiniMax-H3's VAE encoder graph uses), with the columns at
            // the kernel's precision: F16 for an F16 kernel (as ggml_conv_2d makes them), F32 otherwise (ggml_conv_2d
            // narrows an F32 kernel's columns to F16 too; the op's x is read at F32 there).
            need(2);
            ggml_tensor* kernel = src(0);
            ggml_tensor* x = src(1);
            // The platform's convolution as one CONV_2D node the run hands to it, at the kernel's precision (an F32 kernel
            // convolves in F32): the im2col lowering below materializes 9x the activation (a 256-pixel tile's first level:
            // 302 MB of F32 columns) before its product starts. MPSGraph on Metal (TS_VAE_MPS_CONV=0 opts out): MiniMax-H3-
            // Image's encoder, M5 Pro, 201 tiles 31.2 -> 19.3 s. cuDNN on CUDA only with TS_VAE_CUDNN_CONV=1: each of its
            // convolutions runs between two synchronizations, and the same encode on an A40 took 7.39 s against 5.05 s. A
            // shape the library refuses runs on ggml's own CONV_2D kernel.
            if (graph_backend(g) == g_backend && x->type == GGML_TYPE_F32 && ipar(4, 1) == 1 && ipar(5, 1) == 1 &&
                (kernel->type == GGML_TYPE_F32 || kernel->type == GGML_TYPE_F16) && tsg::fast_conv_enabled(false))
            {
                ggml_tensor* k = ggml_is_contiguous(kernel) ? kernel : ggml_cont(ctx, kernel);
                ggml_tensor* xin = ggml_is_contiguous(x) ? x : ggml_cont(ctx, x);
                ggml_tensor* y = ggml_conv_2d_direct(ctx, k, xin, static_cast<int>(ipar(0, 1)), static_cast<int>(ipar(1, 1)),
                                                     static_cast<int>(ipar(2, 0)), static_cast<int>(ipar(3, 0)), 1, 1);   // [OW, OH, OC, N]
                y->op_params[tsg::k_conv_full_precision_param] = kernel->type == GGML_TYPE_F32 ? 1 : 0;
                g->fast_convs++;
                return y;
            }
            ggml_tensor* cols = ggml_im2col(ctx, kernel, x, static_cast<int>(ipar(0, 1)), static_cast<int>(ipar(1, 1)),
                                            static_cast<int>(ipar(2, 0)), static_cast<int>(ipar(3, 0)), static_cast<int>(ipar(4, 1)),
                                            static_cast<int>(ipar(5, 1)), true,
                                            kernel->type == GGML_TYPE_F16 ? GGML_TYPE_F16 : GGML_TYPE_F32);   // [IC KH KW, OW, OH, N]
            ggml_tensor* y = tsg_mul_mat(ctx, ggml_reshape_2d(ctx, cols, cols->ne[0], cols->ne[3] * cols->ne[2] * cols->ne[1]),
                                          ggml_reshape_2d(ctx, kernel, kernel->ne[0] * kernel->ne[1] * kernel->ne[2], kernel->ne[3]));
            y = ggml_reshape_4d(ctx, y, cols->ne[1], cols->ne[2], cols->ne[3], kernel->ne[3]);   // [OW, OH, N, OC]
            return ggml_cont(ctx, ggml_permute(ctx, y, 0, 1, 3, 2));                             // [OW, OH, OC, N]
        }
        case OP_PAD_REFLECT_1D:
        {
            need(1);
            ggml_tensor* x = src(0);
            if (x->type != GGML_TYPE_F32) x = ggml_cast(ctx, x, GGML_TYPE_F32);
            else if (!ggml_is_contiguous(x)) x = ggml_cont(ctx, x);
            const int p0 = static_cast<int>(ipar(0, 0)), p1 = static_cast<int>(ipar(1, 0));
            if (p0 < 0 || p1 < 0 || p0 >= x->ne[0] || p1 >= x->ne[0])
                throw std::runtime_error("graph builder: reflect padding needs each side shorter than the row");
            return ggml_pad_reflect_1d(ctx, x, p0, p1);
        }
        case OP_ADD_ID: need(3); return ggml_add_id(ctx, src(0), src(1), src(2));
        case OP_ARGMAX: need(1); return ggml_argmax(ctx, src(0));
        case OP_SWIGLU: need(1); return ggml_swiglu(ctx, src(0));
        case OP_GEGLU: need(1); return ggml_geglu(ctx, src(0));
        case OP_GELU_ERF: need(1); return ggml_gelu_erf(ctx, src(0));
        case OP_LOG: need(1); return ggml_log(ctx, src(0));
        case OP_CUMSUM: need(1); return ggml_cumsum(ctx, src(0));
        case OP_SWIGLU_OAI: need(2); return ggml_swiglu_oai(ctx, src(0), src(1), fpar(0, 1.702f), fpar(1, 7.0f));
        case OP_HC_COMB:
            need(3);
            return build_hc_comb(g, src(0), src(1), src(2), static_cast<int>(ipar(slots::hc_comb::IP_ITERS, 0)),
                                 fpar(slots::hc_comb::FP_EPS, 0.0f));
        case OP_HC_PRE: need(2); return build_hc_pre(g, src(0), src(1));
        case OP_HC_POST: need(3); return build_hc_post(g, src(0), src(1), src(2), src(slots::hc_post::SRC_COMB));
        case OP_QUANT_ROUND: need(1); return build_quant_round(g, src(0), static_cast<int>(ipar(slots::quant_round::IP_MODE, 0)));
        case OP_SNAKE:
        {
            need(3);
            ggml_tensor* x = src(0);
            ggml_tensor* a = src(1);
            ggml_tensor* b = src(2);
            if (g_backend_type == BACKEND_TYPE_CPU && x->type == GGML_TYPE_F32 && a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 &&
                ggml_can_repeat(a, x) && ggml_can_repeat(b, x) && a->nb[0] == sizeof(float) && b->nb[0] == sizeof(float))
                return ggml_map_custom3(ctx, ggml_is_contiguous(x) ? x : ggml_cont(ctx, x), a, b, snake_f32, GGML_N_TASKS_MAX, nullptr);
            // ggml-cuda, ggml-metal and ggml-vulkan fuse this chain into their snake kernel for channels of samples (x [T, C], a
            // and b [1, C]); rows of channels run it as five elementwise kernels.
            ggml_tensor* sine = ggml_sin(ctx, ggml_mul(ctx, x, a));
            return ggml_add(ctx, x, ggml_mul(ctx, ggml_sqr(ctx, sine), b));
        }
        case OP_POOL_MAX_1D:
            need(1);
            return build_pool_max_1d(g, src(0), src(slots::pool_max_1d::SRC_PINS), ipar(slots::pool_max_1d::IP_BLOCK, 0));
        case OP_SSM_SCAN:
        {
            // ggml_ssm_scan reads x, B and C with contiguous rows and s, dt and A whole: an operand laid out otherwise is
            // copied first (the program's views of a packed projection are strided).
            need(7);
            auto rows = [&](ggml_tensor* t) {
                return t->nb[0] == ggml_type_size(t->type) && t->nb[1] == t->ne[0] * t->nb[0] ? t : ggml_cont(ctx, t);
            };
            auto whole = [&](ggml_tensor* t) { return ggml_is_contiguous(t) ? t : ggml_cont(ctx, t); };
            return ggml_ssm_scan(ctx, whole(src(0)), rows(src(1)), whole(src(2)), whole(src(3)), rows(src(4)), rows(src(5)), src(6),
                                 ipar(0, 1));
        }
        case OP_DEPTHWISE_CONV_2D:
            need(2);
            return depthwise_conv_2d(ctx, src(0), src(1), static_cast<int>(ipar(0, 1)), static_cast<int>(ipar(1, 1)),
                                     static_cast<int>(ipar(2, 0)), static_cast<int>(ipar(3, 0)), static_cast<int>(ipar(4, 1)),
                                     static_cast<int>(ipar(5, 1)));
        case OP_KV_WINDOW:
        {
            need(1);
            namespace k = slots::kv_window;   // the schema requires the first six slots
            // A row-invariant step's attention reads the window a row at a time, as a one-row step does (OP_FLASH_ATTN_EXT):
            // the window it gets is the one-row step's.
            std::int64_t query_rows = ipar(k::IP_QUERY_ROWS, k::IP_QUERY_ROWS_DEFAULT);
            if (row_invariant(g) && decode_size(query_rows)) query_rows = 1;
            ggml_tensor* w = view_kv_cache_window(ctx, src(0), static_cast<int>(ip[k::IP_HEAD_DIM]), static_cast<int>(ip[k::IP_CACHE_SIZE]),
                                                  static_cast<int>(ip[k::IP_KV_HEADS]), static_cast<int>(ip[k::IP_START]),
                                                  static_cast<int>(ip[k::IP_LENGTH]), static_cast<int>(ip[k::IP_KV_TYPE]),
                                                  static_cast<int>(query_rows),
                                                  static_cast<int>(ipar(k::IP_GQA_RATIO, k::IP_GQA_RATIO_DEFAULT)));
            if (w == nullptr) throw std::runtime_error("graph builder: kv window view failed");
            if (w->op == GGML_OP_CONT) ggml_set_name(w, "tsg_kv_window_copy");
            return w;
        }
        default:
            throw std::runtime_error("graph builder: unknown op " + std::to_string(op));
        }
    }

    // The rows from which ggml_metal's prompt kernels run (tsm_moe.h): more than a step's take (tsg_metal_step.h, tsg_metal_gdn_step.h).
    constexpr std::int64_t kPromptRows = 17;

    // An attention every product of which is F32 (GraphAttentionPrecision.ExactF32) on ggml_cuda: TensorSharp's F32 attention
    // (first written for the removed DeepSeek V4.1 engine) on the fused-op backend - split-key online softmax up to TSG_PRECISION_DECODE_COLUMNS
    // queries; above it the compacted sparse kernel where the keys reach TSG_DSV41_SPARSE_MIN_KEYS and the op bounds each
    // row's finite keys (`width`, its KV_MAX: a selection's window + top-k), else tiled F32 SGEMM
    // (tsg_dsv41_owned_sparse_capacity). ggml-cuda's flash attention rounds the queries and the probabilities to F16 and its
    // explicit fallback multiplies at TF32. Null where there is none (the caller then takes F32 accumulation).
    // An exact F32 attention of single query rows on ggml_cpu as explicit F32 products: K and V widened to F32, every key's
    // score one thread's dot product, the masked softmax (sinks included) each row's own, the values one dot product an
    // output. ggml-cpu's flash attention splits one query row's keys (512 or more) across the pool's threads and reduces the
    // partial softmaxes, so that row's arithmetic followed the thread count, and the CPU runtime picks the thread count by
    // the step's width (cpu_pool_for_step: the decode pool up to kCpuDecodeRows product rows, the prompt pool past it): a
    // request decoding alone (16 threads on an M5 Pro) and in a step of 8 requests (17) rounded otherwise, and DeepSeek
    // V4.1's cache rounding and top-k selections made that 2e-1 in its logits. These products are the same at any thread
    // count. Null where the operands do not fit (the caller then takes ggml's attention).
    ggml_tensor* exact_f32_attention_rows(TsgGraph* g, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, ggml_tensor* mask,
                                          ggml_tensor* sinks, float scale)
    {
        auto floating = [](const ggml_tensor* t) { return t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16; };
        if (q->type != GGML_TYPE_F32 || !floating(k) || !floating(v) || q->ne[0] != k->ne[0] || k->ne[1] != v->ne[1]
            || q->ne[2] % k->ne[2] != 0 || q->ne[2] % v->ne[2] != 0 || q->ne[3] % k->ne[3] != 0 || q->ne[3] % v->ne[3] != 0)
            return nullptr;
        if (mask != nullptr && (!floating(mask) || mask->ne[0] < k->ne[1] || mask->ne[1] < q->ne[1]
                                || q->ne[2] % mask->ne[2] != 0 || q->ne[3] % mask->ne[3] != 0))
            return nullptr;
        if (sinks != nullptr && (sinks->type != GGML_TYPE_F32 || ggml_nelements(sinks) != q->ne[2] || !ggml_is_vector(sinks)))
            return nullptr;
        ggml_context* ctx = g->ctx;
        ggml_tensor* kf = ggml_cast(ctx, k, GGML_TYPE_F32);                                  // [D, N, Hk, B]
        ggml_tensor* vt = ggml_cont(ctx, ggml_transpose(ctx, ggml_cast(ctx, v, GGML_TYPE_F32)));   // [N, Dv, Hv, B]
        ggml_tensor* scores = tsg_mul_mat(ctx, kf, ggml_is_contiguous(q) ? q : ggml_cont(ctx, q));   // [N, T, H, B]
        ggml_tensor* m = mask;
        if (m != nullptr && m->ne[0] != k->ne[1])
            m = ggml_cont(ctx, ggml_view_4d(ctx, m, k->ne[1], m->ne[1], m->ne[2], m->ne[3], m->nb[1], m->nb[2], m->nb[3], 0));
        else if (m != nullptr && !ggml_is_contiguous(m))
            m = ggml_cont(ctx, m);
        ggml_tensor* probs = ggml_soft_max_ext(ctx, scores, m, scale, 0.0f);
        if (sinks != nullptr) ggml_soft_max_add_sinks(probs, sinks);
        ggml_tensor* out = tsg_mul_mat(ctx, vt, probs);                                     // [Dv, T, H, B]
        return ggml_cont(ctx, ggml_permute(ctx, out, 0, 2, 1, 3));                           // [Dv, H, T, B]: flash attention's layout
    }

    ggml_tensor* try_exact_f32_attention(TsgGraph* g, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, ggml_tensor* mask,
                                         ggml_tensor* sinks, float scale, std::int64_t width)
    {
        // ggml_cpu: single query rows (decode, a one-token chunk) as explicit F32 products, the same at any thread count.
        if (g_backend_type == BACKEND_TYPE_CPU && q->ne[1] == 1)
            return exact_f32_attention_rows(g, q, k, v, mask, sinks, scale);
#if defined(TSG_GGML_USE_CUDA)
        if (g_backend_type != BACKEND_TYPE_CUDA || inkling_backend() == nullptr) return nullptr;
        auto floating = [](const ggml_tensor* t) { return t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16; };
        if (q->type != GGML_TYPE_F32 || !floating(k) || !floating(v) || q->ne[0] != k->ne[0] || k->ne[1] != v->ne[1]
            || q->ne[0] > 2048 || v->ne[0] > 2048 || q->ne[2] % k->ne[2] != 0 || q->ne[2] % v->ne[2] != 0
            || q->ne[3] % k->ne[3] != 0 || q->ne[3] % v->ne[3] != 0)
            return nullptr;
        if (mask != nullptr && (!floating(mask) || mask->ne[0] < k->ne[1] || mask->ne[1] < q->ne[1]
                                || q->ne[2] % mask->ne[2] != 0 || q->ne[3] % mask->ne[3] != 0))
            return nullptr;
        if (sinks != nullptr && (sinks->type != GGML_TYPE_F32 || ggml_nelements(sinks) != q->ne[2] || !ggml_is_vector(sinks)))
            return nullptr;
        ggml_context* ctx = g->ctx;
        if (!ggml_is_contiguous(q)) q = ggml_cont(ctx, q);
        const int capacity = mask != nullptr && width > 0 && width < INT32_MAX
            ? tsg_dsv41_owned_sparse_capacity(q->ne[1], k->ne[1], width, 0) : 0;
        ggml_tensor* out = capacity > 0 ? tsg_attention_f32_sparse(ctx, q, k, v, mask, sinks, scale, capacity)
                                        : tsg_attention_f32(ctx, q, k, v, mask, sinks, scale);   // [Dv, H, T, B]: flash attention's layout
        g->owned_nodes++;   // the graph runs on the fused-op backend, which launches the attention's own kernels
        // Past the decode-class query count the dense form is tiled F32 SGEMM (tsg_matmul_f32 nodes; attention_impl).
        if (capacity == 0 && q->ne[1] > TSG_PRECISION_DECODE_COLUMNS) g->exact_products = true;
        return out;
#else
        (void) g; (void) q; (void) k; (void) v; (void) mask; (void) sinks; (void) scale; (void) width;
        return nullptr;
#endif
    }

#if defined(TSG_GGML_USE_CUDA)
    // GraphAttentionPrecision.TensorCores on ggml_cuda: an unmasked attention of 64- or 72-wide heads, no grouped heads, as
    // TensorSharp's tensor-core vision attention (tsg_vision_attention_mma: Q, K and V rounded to F16, scores, softmax and
    // output in F32, on sm_80+), which the per-op Qwen-VL tower ran. ggml-cuda has no tensor-core or vec flash-attention
    // kernel for 72-wide heads: its tile kernel accumulates in F16 on fast-F16 GPUs and ignores GGML_PREC_F32. Null where
    // it does not apply (the caller's flash attention then runs at GGML_PREC_F32).
    ggml_tensor* try_tensor_core_attention(TsgGraph* g, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, float scale)
    {
        if (g_backend_type != BACKEND_TYPE_CUDA || inkling_backend() == nullptr || !tsg_vision_mma_supported(g_backend)) return nullptr;
        const auto floating = [](const ggml_tensor* t) { return t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16; };
        if (q->type != GGML_TYPE_F32 || !floating(k) || !floating(v) || (q->ne[0] != 64 && q->ne[0] != 72)
            || k->ne[0] != q->ne[0] || v->ne[0] != q->ne[0] || v->ne[1] != k->ne[1] || q->ne[2] != k->ne[2] || q->ne[2] != v->ne[2]
            || q->ne[3] != k->ne[3] || q->ne[3] != v->ne[3])
            return nullptr;
        g->owned_nodes++;   // the graph runs on the fused-op backend, which launches the attention's own kernel
        return tsg_vision_attention_mma(g->ctx, q, k, v, scale);
    }
#endif

#if defined(TSG_GGML_USE_CUDA)
    // A tensor-core linear (tsg_linear_f16, which an F16-operand, F32-accumulation weight product lowers to on ggml_cuda) and
    // the epilogue it carries so far: `t` is its [N, T] rows.
    struct TensorCoreLinear
    {
        ggml_tensor* w = nullptr;
        ggml_tensor* x = nullptr;
        ggml_tensor* bias = nullptr;
        bool residual = false;
        bool gelu = false;
    };

    bool tensor_core_linear_of(const ggml_tensor* t, TensorCoreLinear& out)
    {
        if (t == nullptr || t->op != GGML_OP_VIEW || t->view_src == nullptr || t->view_offs != 0) return false;
        const ggml_tensor* node = t->view_src;
        if (node->op != GGML_OP_CUSTOM) return false;
        ggml_custom_op_params p;
        std::memcpy(&p, node->op_params, sizeof(p));
        const auto* d = static_cast<const tsg_dsv4_fused_desc*>(p.userdata);
        if (d == nullptr || d->magic != TSG_DSV4_FUSED_MAGIC || d->kind != TSG_VISION_LINEAR_F16) return false;
        out.w = node->src[0];
        out.x = node->src[1];
        out.bias = d->i0 != 0 ? node->src[2] : nullptr;
        out.residual = d->i1 != 0;
        out.gelu = d->i2 != 0;
        return t->ne[0] == out.w->ne[1] && t->ne[1] == out.x->ne[1] && t->ne[2] == 1 && t->ne[3] == 1;
    }

    // An add over a tensor-core linear's rows folded into its GEMM's epilogue, as the per-op Qwen-VL tower ran it: its bias
    // (an F32 vector of its N values) on an unbiased linear, then a residual (F32 rows of its shape) on a biased one. The
    // separate adds were full passes over the rows: at 8,112 patches Qwen3.5-9B's tower spent about 45 ms of an A40's encode in
    // them. Null where neither applies.
    ggml_tensor* fold_linear_add(TsgGraph* g, ggml_tensor* a, ggml_tensor* b)
    {
        if (g_backend_type != BACKEND_TYPE_CUDA) return nullptr;
        for (int side = 0; side < 2; side++)
        {
            ggml_tensor* lin = side == 0 ? a : b;
            ggml_tensor* other = side == 0 ? b : a;
            TensorCoreLinear l;
            if (!tensor_core_linear_of(lin, l) || l.residual || l.gelu || other->type != GGML_TYPE_F32 || !ggml_is_contiguous(other))
                continue;
            if (l.bias == nullptr && ggml_nelements(other) == lin->ne[0])
                return tsg_linear_f16(g->ctx, l.w, l.x, other, nullptr, false);
            if (l.bias != nullptr && ggml_are_same_shape(other, lin))
                return tsg_linear_f16(g->ctx, l.w, l.x, l.bias, other, false);
        }
        return nullptr;
    }

    // ggml's tanh GELU of a biased tensor-core linear's rows folded into its epilogue (F16 rows out, what the next tensor-core
    // linear reads), as the per-op Qwen-VL tower ran its MLPs. Null where it does not apply.
    ggml_tensor* fold_linear_gelu(TsgGraph* g, ggml_tensor* a)
    {
        TensorCoreLinear l;
        if (g_backend_type != BACKEND_TYPE_CUDA || !tensor_core_linear_of(a, l) || l.bias == nullptr || l.residual || l.gelu)
            return nullptr;
        return tsg_linear_f16(g->ctx, l.w, l.x, l.bias, nullptr, true);
    }
#endif

#if defined(TSG_GGML_USE_METAL)
    // Attention of many rows over every key, no mask, on TensorSharp's kernels (tsg_metal_full_attn.h) where the program has its keys and
    // values rounded to halves: the kernels round them, so a cast that only this attention reads is never computed. Null where it does not
    // apply; a few rows (a decoder's step) stay on ggml's kernels.
    ggml_tensor* try_full_attention(TsgGraph* g, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, float scale)
    {
        constexpr std::int64_t kFullAttentionRows = 17;
        if (g_backend_type != BACKEND_TYPE_METAL || g->ranked || g->wide_token_products || g->dit_regions != 0 || g->fast_convs != 0 || q->ne[1] < kFullAttentionRows
            || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16)
            return nullptr;
        auto* keys = const_cast<ggml_tensor*>(tsg::metal_full_attention_operand(k));
        auto* values = const_cast<ggml_tensor*>(tsg::metal_full_attention_operand(v));
        if (!tsg::metal_full_attention_takes(q, keys, values) || !tsg::metal_full_attention_available(graph_backend(g))
            || !tsg::metal_graph_ops_available(graph_backend(g)))
            return nullptr;
        ggml_tensor* node = owned_node(g, TSG_GRAPH_FULL_ATTENTION, q->ne[0], q->ne[2], q->ne[1] + tsg::metal_full_attention_rows(q, keys), 1,
                                       { q, keys, values }, 0, "attention without a mask");
        g->owned_descs.back().f0 = scale;
        return ggml_view_3d(g->ctx, node, node->ne[0], node->ne[1], q->ne[1], node->nb[1], node->nb[2], 0);
    }

    // The best pools of an index for each row, [top, rows], by a node of TensorSharp's kernels (tsg_metal_prompt_picks.h).
    ggml_tensor* index_picks(TsgGraph* g, const tsg::MetalPromptPicks& p)
    {
        const std::int64_t rows = p.q->ne[2];
        ggml_tensor* node = owned_node(g, TSG_GRAPH_PROMPT_PICKS, p.top, rows + tsg::metal_prompt_picks_rows(p), 1, 1,
                                       { p.q, p.keys, p.weights, p.mask, p.rows }, 0, "the picks of a prompt's index", GGML_TYPE_I32);
        g->causal_readers.emplace_back(p.mask, &g->owned_descs.back());
        return ggml_view_2d(g->ctx, node, p.top, rows, node->nb[1], 0);
    }

    // The pools that an attention's rows keep, where they are the best of an index's scores, on TensorSharp's kernels
    // (tsg_metal_prompt_picks.h): picks of -1 for what a row does not see, so that the attention needs no scores. As they are elsewhere.
    void pick_prompt_pools(TsgGraph* g, tsg::MetalPromptAttention& a)
    {
        const tsg::MetalPromptPicks p = tsg::metal_prompt_picks_of(a.picks);
        // (Picks without scores keep whatever the attention's own mask leaves them: the same where the index went by that mask.)
        if (p.scores == nullptr || (a.scores != nullptr ? a.scores != p.scores : a.mask != p.mask) || !tsg::metal_prompt_picks_takes(p)
            || !tsg::metal_prompt_picks_available(graph_backend(g)))
            return;
        ggml_tensor*& picks = g->prompt_picks[{ p.scores, p.top }];
        if (picks == nullptr) picks = index_picks(g, p);
        a.picks = picks;
        a.scores = nullptr;
    }

    // The attention of a prompt's rows over F16 caches on TensorSharp's kernels (tsg_metal_prompt_attn.h). Under a TopKMask it reads the
    // cells that the mask would leave open, by its operands: no mask is written. A causal mask that a run gives by its pattern is not
    // read either. Null where it does not apply.
    ggml_tensor* try_prompt_attention(TsgGraph* g, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, ggml_tensor* mask, float scale)
    {
        if (g_backend_type != BACKEND_TYPE_METAL || g->ranked || g->wide_token_products || g->dit_regions != 0 || g->fast_convs != 0 || q->ne[1] < kPromptRows)
            return nullptr;
        tsg::MetalPromptAttention a = tsg::metal_prompt_attention_of(q, k, v, mask);
        if (!tsg::metal_prompt_attention_takes(a) || !tsg::metal_prompt_attention_available(graph_backend(g))
            || !tsg::metal_graph_ops_available(graph_backend(g)))
            return nullptr;
        pick_prompt_pools(g, a);
        ggml_tensor* node = owned_node(g, TSG_GRAPH_PROMPT_ATTENTION, q->ne[0], q->ne[2], q->ne[1] + tsg::metal_prompt_attention_rows(a), 1,
                                       { q, k, v, a.mask, a.picks, a.scores, a.pools, a.extras }, 0, "a prompt's attention");
        tsg_dsv4_fused_desc& d = g->owned_descs.back();
        d.f0 = scale;
        d.i3 = (a.picks != nullptr ? 1 : 0) | (a.scores != nullptr ? 2 : 0) | (a.pools != nullptr ? 4 : 0) | (a.extras != nullptr ? 8 : 0);
        g->causal_readers.emplace_back(a.mask, &d);
        return ggml_view_3d(g->ctx, node, node->ne[0], node->ne[1], q->ne[1], node->nb[1], node->nb[2], 0);
    }
#endif

    // GraphFusion.IndexPicks on ggml_metal, for a prompt's rows and for a step's: a node that reads the keys in their cache and keeps no
    // scores. False, and the region's own ops: other shapes, or a device without the kernels.
    bool try_lower_index_picks(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip, std::vector<ggml_tensor*>& results)
    {
        if (kind != FUSED_INDEX_PICKS || g_backend_type != BACKEND_TYPE_METAL || g->ranked || ns != 4 || nip != 1) return false;
#if defined(TSG_GGML_USE_METAL)
        tsg::MetalPromptPicks p;
        p.q = node_at(g, s[0]);
        p.keys = node_at(g, s[1]);
        p.weights = node_at(g, s[2]);
        p.mask = node_at(g, s[3]);
        p.top = ip[0];
        if (!tsg::metal_prompt_picks_takes(p) || !tsg::metal_prompt_picks_available(graph_backend(g)) || !tsg::metal_graph_ops_available(graph_backend(g)))
            return false;
        results = { index_picks(g, p) };
        return true;
#else
        (void) g; (void) s; (void) ip; (void) results;
        return false;
#endif
    }

    // The same without the tensor API: a prompt chunk's flash attention over a wide window, where each mask row leaves at most `width`
    // finite cells. Compact the selection into ascending cell lists and run tsm_qsa_attn. When the mask is a TopKMask, its operands
    // already specify the selection, so the compact pass can skip building the mask. Null where it does not apply.
    ggml_tensor* try_selected_attention(TsgGraph* g, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, ggml_tensor* mask,
                                        float scale, std::int64_t width)
    {
#if defined(TSG_GGML_USE_METAL)
        if (g_backend_type != BACKEND_TYPE_METAL || mask == nullptr || width <= 0) return nullptr;
        const std::int64_t D = q->ne[0], T = q->ne[1], heads = q->ne[2], cells = k->ne[1], kv_heads = k->ne[2];
        if (T < kPromptRows || g->ranked || q->type != GGML_TYPE_F32 || q->ne[3] != 1 || v->ne[0] != D || v->ne[1] != cells || v->ne[2] != kv_heads
            || mask->ne[0] != cells || mask->ne[1] != T || mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(mask) || !tsg::metal_graph_ops_available(graph_backend(g)))
            return nullptr;
        for (const ggml_tensor* c : { k, v })
            if (c->type != GGML_TYPE_F16 || c->nb[0] != 2 || c->nb[1] % 8 != 0 || c->nb[2] % 8 != 0) return nullptr;
        if (!tsm::qsa_attn_supported(graph_backend(g), static_cast<int>(D), static_cast<int>(heads), static_cast<int>(kv_heads),
                                     k->type, static_cast<int>(cells)))
            return nullptr;
        const int w = static_cast<int>(width), n_head = static_cast<int>(heads), n_head_kv = static_cast<int>(kv_heads);
        const std::int64_t rows = tsm::selected_attention_rows(T, n_head, n_head_kv, w);
        ggml_tensor* queries = ggml_cont(g->ctx, q);   // as the kernel reads them, [D, T, H]
        ggml_tensor* node;
        if (tsm::qsa_compact_picks_supported(mask))
        {
            ggml_tensor *picks = mask->src[1], *scores = mask->src[2], *blocks = mask->src[3], *extra = mask->src[4];
            node = owned_node(g, tsm::TSG_METAL_SELECTED_ATTENTION, D * heads, rows, 1, 1,
                              { queries, k, v, mask->src[0], picks, scores ? scores : picks, blocks ? blocks : picks, extra ? extra : picks }, w, "a prompt's attention over chosen cells");
            g->owned_descs.back().i1 = (scores ? 1 : 0) | (blocks ? 2 : 0) | (extra ? 4 : 0);
        }
        else node = owned_node(g, tsm::TSG_METAL_SELECTED_ATTENTION, D * heads, rows, 1, 1, { queries, k, v, mask }, w, "a prompt's attention over chosen cells");
        g->owned_descs.back().f0 = scale;
        return ggml_view_3d(g->ctx, node, D, heads, T, static_cast<std::size_t>(D) * sizeof(float), node->nb[1], 0);
#else
        (void) g; (void) q; (void) k; (void) v; (void) mask; (void) scale; (void) width;
        return nullptr;
#endif
    }

    // A served DiT region's segment table: its values checked (sorted, contiguous, covering the region's rows, each
    // column base plus the region's largest offset inside the modulation matrix) into the rows the kernels read.
    bool fill_segments(HostSegments& h, const void* data, std::size_t bytes, std::string& why)
    {
        const std::size_t n = h.segs.size() / 4;
        if (data == nullptr || bytes < n * 3 * sizeof(std::int32_t))
        {
            why = "the segment table input has " + std::to_string(bytes) + " bytes for " + std::to_string(n) + " segments";
            return false;
        }
        const auto* v = static_cast<const std::int32_t*>(data);
        std::int64_t next = 0;
        // Checked whole before any row is written: a table refused keeps no half of it for a later run.
        h.filled = false;
        for (std::size_t i = 0; i < n; i++)
        {
            const std::int32_t start = v[3 * i], end = v[3 * i + 1], col = v[3 * i + 2];
            if (start != next || end < start)
            {
                why = "segment " + std::to_string(i) + " [" + std::to_string(start) + ", " + std::to_string(end)
                      + ") does not continue at row " + std::to_string(next);
                return false;
            }
            if (col < 0 || col + h.max_offset >= h.columns)
            {
                why = "segment " + std::to_string(i) + "'s column base " + std::to_string(col) + " + "
                      + std::to_string(h.max_offset) + " is outside " + std::to_string(h.columns) + " columns";
                return false;
            }
            next = end;
        }
        if (next != h.rows)
        {
            why = "the segments cover " + std::to_string(next) + " rows of " + std::to_string(h.rows);
            return false;
        }
        for (std::size_t i = 0; i < n; i++)
        {
            h.segs[4 * i] = v[3 * i];
            h.segs[4 * i + 1] = v[3 * i + 1];
            h.segs[4 * i + 2] = v[3 * i + 2];
            h.segs[4 * i + 3] = 0;
        }
        h.filled = true;
        return true;
    }

    // F32 rows a fused DiT kernel reads in place: 2-D, elements contiguous, rows a whole number of floats apart.
    bool dit_rows(const ggml_tensor* t)
    {
        return t != nullptr && t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->nb[1] % sizeof(float) == 0
            && t->ne[2] == 1 && t->ne[3] == 1;
    }

    bool dit_vector(const ggml_tensor* t, std::int64_t n)
    {
        return t != nullptr && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == n;
    }

    // The rows from which a wide program's products take its wide routes (its family's, or MiniMax-H3's).
    std::int64_t wide_min_rows(const TsgGraph* g)
    {
        if (g->wide_routes.min_rows > 0) return g->wide_routes.min_rows;
#if defined(TSG_GGML_USE_CUDA)
        return tsg::h3_cublas_min_rows();
#else
        return 1024;
#endif
    }

    // Whether a weight [K, N] of ggml `type` whose host bytes are `rows` is held in the rotated INT8 form (tsg_int8_rot.h)
    // on `backend`, and from what: published rotated rows (an I8 weight registered with tsg::int8_rot_register_codes) always;
    // with `wide` >= 0 (a wide program's projection; the routes' flag word, bit 2: float weights stay ggml's) and
    // --diffusion-products int8 a quantized weight, or a BF16 one where the family's routes send float weights to the wide
    // route. The backend's kernels must take the shape.
    bool int8rot_weight(ggml_backend_t backend, const void* rows, int type, std::int64_t K, std::int64_t N, int wide,
                        tsg::Int8RotSource& source, bool& published)
    {
        published = type == GGML_TYPE_I8 && rows != nullptr && tsg::int8_rot_registered(rows, K, N, source);
        if (!published)
        {
            if (wide < 0 || type < 0 || type >= GGML_TYPE_COUNT || !tsg::int8_rot_chosen(backend)) return false;
            const ggml_type t = static_cast<ggml_type>(type);
            if (!(ggml_is_quantized(t) || (t == GGML_TYPE_BF16 && (wide & 4) == 0))) return false;
            source.type = type;
            source.data = rows;
        }
        return tsg::int8_rot_takes(source.type, K, N) && tsg::int8_rot_shape(backend, K, N, 0);
    }

    // What int8rot_product reads: the weight's leaf and the bytes of its rows there, and the tensor whose rows are the
    // tokens (x, or fc1's [gate | value] under x's SwiGLU).
    struct Int8RotOperands
    {
        Leaf* leaf = nullptr;
        std::size_t offset = 0;
        ggml_tensor* tokens = nullptr;
        bool swiglu = false;
        tsg::Int8RotSource source;   // the rows' source: the stored weight, or published codes
    };

    // Whether a product w · x of a wide program runs in the rotated INT8 form (tsg_int8_rot.h) and what it reads:
    // --diffusion-products int8 on a backend with the form's kernels; w a weight leaf, or whole rows of one, of a quantized
    // type (a BF16 weight too where the family's routes send float weights to the wide route) and of whole tiles; x F32
    // rows, or a SwiGLU of [gate | value] rows (the tokens' pass then reads it through the SwiGLU, and the GLU node and its
    // F32 result leave the graph), of the route's width or more.
    //
    // A weight leaf of type I8 whose bytes are registered as published rotated rows (tsg::int8_rot_register_codes: a
    // ComfyUI int8_convrot / W4A8 / W6A8 checkpoint's projection) is the form already: its products take it in any program
    // and at any width, whatever the option says.
    bool int8rot_operands(TsgGraph* g, ggml_tensor* w, ggml_tensor* x, Int8RotOperands& o)
    {
        if (w == nullptr || x == nullptr) return false;
        ggml_backend_t backend = graph_backend(g);
        if (w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w)) return false;
        const std::int64_t K = w->ne[0], N = w->ne[1];
        o.leaf = leaf_of(g, w->view_src != nullptr ? w->view_src : w);
        if (o.leaf == nullptr || o.leaf->role != LEAF_WEIGHT || o.leaf->data == nullptr || o.leaf->host_only) return false;
        o.offset = w->view_src != nullptr ? w->view_offs : 0;
        const std::size_t row = ggml_row_size(w->type, K);
        if (o.offset % row != 0 || o.offset + row * static_cast<std::size_t>(N) > o.leaf->bytes) return false;
        const void* rows = static_cast<const char*>(o.leaf->data) + o.offset;
        // A rank's products run as stored there, and published rows have no product at all.
        if (!takes_dit_nodes(g)) return false;
        bool published = false;
        const int wide = g->wide_token_products ? (g->wide_routes.float_weights_on_ggml ? 4 : 0) : -1;
        if (!int8rot_weight(backend, rows, static_cast<int>(w->type), K, N, wide, o.source, published)) return false;
        if (!tsg::int8_rot_shape(backend, K, N, x->ne[1])) return false;
        o.tokens = x;
        o.swiglu = false;
        if (x->op == GGML_OP_GLU && ggml_get_glu_op(x) == GGML_GLU_OP_SWIGLU && x->src[1] == nullptr && x->src[0] != nullptr
            && ggml_get_op_params_i32(x, 1) == 0 && x->src[0]->ne[0] == 2 * x->ne[0])
        {
            o.tokens = x->src[0];
            o.swiglu = true;
        }
#if defined(TSG_GGML_USE_METAL)
        // ggml_metal reads the SwiGLU in its rotation kernel: unrotated published rows' tokens are x itself there.
        if (o.swiglu && published && o.source.group < 4 && g_backend_type == BACKEND_TYPE_METAL)
        {
            o.tokens = x;
            o.swiglu = false;
        }
#endif
        if (!dit_rows(o.tokens) || o.tokens->ne[0] != (o.swiglu ? 2 * K : K) || o.tokens->ne[1] != x->ne[1]) return false;
        if (x->ne[2] != 1 || x->ne[3] != 1 || x->ne[1] > INT32_MAX) return false;
        // A weight is in the form because it was made resident in it (TSGgml_GraphPreloadWideWeights: a block's projection,
        // whose stored bytes are then not on the device; its products are the form's at any sequence length), never because
        // a graph happens to multiply by it: a model that holds its weights as stored (no room for the rows beside a step's
        // memory) keeps them so. Published rows have no other form and are made when first multiplied.
        return published || tsg::int8_rot_held(backend, rows, K, N) != nullptr;
    }

    ggml_tensor* int8rot_tokens(TsgGraph* g, ggml_tensor* x, bool swiglu, int group)
    {
        ggml_tensor*& tokens = g->int8rot_tokens[std::make_tuple(static_cast<const ggml_tensor*>(x), swiglu ? 1 : 0, group)];
        if (tokens == nullptr) tokens = tsg::h3_int8rot_tokens_node(g->ctx, x, group, swiglu);
        return tokens;
    }

    // A wide program's product w · x in the rotated INT8 form (tsg_int8_rot.h; int8rot_operands says when): the weight's
    // rotated rows, made once (here, or when the model's weights were preloaded) and kept on the device in the stored
    // weight's place, times the tokens' codes, which every product of the same tokens shares (q, k and v). Null: the
    // product as the backend runs the stored weight (also where the device had no room for the rows).
    // The rotated rows of the weight int8rot_operands accepted, held by the graph; the leaf is then bound only for a reader of
    // its stored bytes. Null where the device had no room for them.
    const tsg::Int8Rot* int8rot_rows(TsgGraph* g, ggml_tensor* w, Int8RotOperands& o)
    {
        std::shared_ptr<const tsg::Int8Rot> weight;
        {
            ScopedRank scope(g->rank);   // a layer split's stages are recorded from one thread
            weight = tsg::int8_rot_of(graph_backend(g), o.source.data, o.source, w->ne[0], w->ne[1]);
        }
        if (weight == nullptr) return nullptr;
        g->int8rot_weights.push_back(weight);
        o.leaf->packed = true;
        return weight.get();
    }

    ggml_tensor* int8rot_product(TsgGraph* g, ggml_tensor* w, ggml_tensor* x)
    {
        Int8RotOperands o;
        if (!int8rot_operands(g, w, x, o)) return nullptr;
        const tsg::Int8Rot* weight = int8rot_rows(g, w, o);
        if (weight == nullptr) return nullptr;
        ggml_tensor* out = tsg::h3_int8rot_gemm_node(g->ctx, int8rot_tokens(g, o.tokens, o.swiglu, weight->group), weight, x->ne[1]);
        g->dit_regions++;
        g->widest_product_rows = std::max(g->widest_product_rows, x->ne[1]);
        return out;
    }

    // The host rows of a served region's segment table: the leaf (an input, or a weight with host bytes) holding I32 [3, n]
    // with n within what the kernels take (max_segments). Null where the table cannot be read on the host.
    HostSegments* host_segment_table(TsgGraph* g, ggml_tensor* table, std::int64_t rows, std::int64_t columns, std::int64_t max_offset,
                                     std::int64_t max_segments)
    {
        Leaf* leaf = leaf_of(g, table);
        if (leaf == nullptr || leaf->role == LEAF_STATE || table->type != GGML_TYPE_I32 || table->ne[0] != 3 || table->ne[2] != 1
            || table->ne[3] != 1)
            return nullptr;
        const std::int64_t n = table->ne[1];
        if (n < 1 || n > max_segments || max_offset < 0) return nullptr;
        // Every block's regions read the step's one table: one set of host rows a (table, sequence, matrix) they share.
        for (const auto& known : g->host_segments)
            if (known->leaf == table && known->rows == rows && known->columns == columns && known->max_offset == max_offset)
                return known.get();
        auto h = std::make_unique<HostSegments>();
        h->leaf = table;
        h->rows = rows;
        h->columns = columns;
        h->max_offset = max_offset;
        h->segs.assign(static_cast<std::size_t>(4 * n), 0);
        if (leaf->role == LEAF_WEIGHT)
        {
            std::string why;
            if (!fill_segments(*h, leaf->data, leaf->bytes, why)) return nullptr;   // the ops then compute the region
        }
        g->host_segments.push_back(std::move(h));
        return g->host_segments.back().get();
    }

    [[maybe_unused]] bool f32_contiguous(const ggml_tensor* t) { return t != nullptr && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t); }

    // A custom node may read more independent slot leaves than ggml's src array can hold. Make each such leaf visible
    // to graph allocation and the per-run input uploader, and keep its bound memory until the end of the run.
    [[maybe_unused]] void keep_indirect_graph_leaf(TsgGraph* g, ggml_tensor* leaf)
    {
        ggml_set_output(leaf);
        g->effects.push_back(leaf);
        g->order.emplace_back(0, static_cast<int>(g->effects.size()) - 1);
    }

#if defined(TSG_GGML_USE_CUDA)
    // A wide program's gated residual written as plain ops, base + update * gate with gate one F32 vector for every row (a
    // shared AdaLN's tanh gate: Qwen-Image-2.1's blocks; MiniMax-H3's final layer's n + n * scale): on ggml_cuda one
    // H3_FUSED_SEG_RESIDUAL node over a one-segment table, the node GraphDitRegions' GatedResidual lowers to
    // (try_lower_dit_segments). The MUL writes [hidden, rows] and the ADD reads it back with the base: two passes over the
    // rows where the node reads base and update and writes the sum once. Its kernel rounds the multiply and the add each on
    // its own, in the ops' order, so the values are the ops' bit for bit. The MUL node itself leaves the graph when the ADD
    // was its only reader. Null (the ADD is built) where the operands are not such rows, in a rank's graph, where the fused
    // stages are off (TS_H3_FUSED) or TS_DIT_SEGMENT_NODES=0.
    ggml_tensor* fold_gated_residual(TsgGraph* g, ggml_tensor* a, ggml_tensor* b)
    {
        if (!g->wide_token_products || !takes_dit_nodes(g) || g_backend_type != BACKEND_TYPE_CUDA || !tsg::h3_fused_enabled())
            return nullptr;
        static const bool off = [] {
            const char* e = std::getenv("TS_DIT_SEGMENT_NODES");
            return e != nullptr && e[0] == '0';
        }();
        if (off) return nullptr;
        for (int side = 0; side < 2; side++)
        {
            ggml_tensor* base = side == 0 ? a : b;
            ggml_tensor* mul = side == 0 ? b : a;
            if (mul == nullptr || base == nullptr || mul->op != GGML_OP_MUL || mul->src[0] == nullptr || mul->src[1] == nullptr) continue;
            ggml_tensor* update = mul->src[0];
            ggml_tensor* gate = mul->src[1];
            if (!dit_rows(base) || !dit_rows(update) || !dit_rows(mul) || !dit_rows(gate)) continue;
            const std::int64_t hidden = base->ne[0], rows = base->ne[1];
            if (update->ne[0] != hidden || update->ne[1] != rows || mul->ne[0] != hidden || mul->ne[1] != rows) continue;
            if (gate->ne[0] != hidden || gate->ne[1] != 1 || rows < 2 || hidden > INT32_MAX || rows > INT32_MAX) continue;
            // One segment, every row, the gate's one column: host rows the graph owns (no table input refills them).
            HostSegments* segs = nullptr;
            for (const auto& known : g->host_segments)
                if (known->leaf == nullptr && known->rows == rows && known->columns == 1 && known->max_offset == 0)
                    segs = known.get();
            if (segs == nullptr)
            {
                auto h = std::make_unique<HostSegments>();
                h->rows = rows;
                h->columns = 1;
                h->segs = { 0, static_cast<std::int32_t>(rows), 0, 0 };
                h->filled = true;
                g->host_segments.push_back(std::move(h));
                segs = g->host_segments.back().get();
            }
            tsg::H3FusedParams p{};
            p.kind = tsg::H3_FUSED_SEG_RESIDUAL;
            p.a = 0;
            p.segments = segs->segs.data();
            p.nseg = 1;
            return tsg::h3_fused_node(g->ctx, hidden, rows, { base, gate, update }, p);
        }
        return nullptr;
    }

    // GraphFusion's diffusion-transformer kinds served inside the graph on ggml_cuda, in a program marked WideTokenProducts:
    // the region becomes the DiT offload's GGML_OP_CUSTOM node(s) (tsg::h3_fused_node, the nodes MiniMax-H3's native DiT
    // builds), made from the region's inputs now, in the graph allocator's memory; its ops are numbered and not built, and
    // TSGgml_GraphRun runs the graph through tsg::dit_offload_compute. False (the ops are built) where the operands, the
    // device or a switch (TS_H3_FUSED, TS_H3_CUDNN_ATTENTION, TS_H3_CUBLAS_MATMUL) say otherwise.
#if defined(TSG_GGML_USE_CUDA)
    // The fused-op backend wrapping the active rank's ggml-cuda backend (made once a rank, freed with the rank's backend), or
    // null where it cannot be made. One wrapper for the last backend asked had made a new one (a private cuBLAS handle with
    // its 64 MiB workspace) at every switch between two ranks and never freed the old: a two-GPU layer split, whose stages
    // run on their own ranks, lost 64 MiB a GPU at every decode step until the GPUs were full.
    ggml_backend_t inkling_backend()
    {
        if (g_backend == nullptr) return nullptr;
        auto& state = tsg::dev();
        std::lock_guard<std::mutex> lock(state.inkling_fused_mutex);
        if (!state.inkling_fused_made)
        {
            state.inkling_fused_backend = tsg_dsv4_fused_backend_try_init(g_backend);
            state.inkling_fused_made = true;
        }
        return state.inkling_fused_backend;
    }

    // Which Inkling kinds are served (TS_INKLING_FUSED: unset or "1" all of them, "0" none, else a list of clip, conv, mix,
    // control, route, situ and sum): a switch for measuring and bisecting the fused kernels against the region's ops.
    unsigned inkling_fused_mask()
    {
        static const unsigned mask = []() -> unsigned
        {
            const char* e = std::getenv("TS_INKLING_FUSED");
            if (e == nullptr || *e == 0 || std::strcmp(e, "1") == 0 || std::strcmp(e, "all") == 0) return 0x7FFu;
            if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0) return 0u;
            static const char* names[] = { "clip", "conv", "mix", "control", "route", "situ", "sum", "experts", "convbatch", "pick",
                                           "reltable" };
            const std::string list(e);
            unsigned m = 0;
            for (int i = 0; i < 11; i++)
                if (list.find(names[i]) != std::string::npos) m |= 1u << i;
            return m;
        }();
        return mask;
    }

    ggml_tensor* inkling_node(TsgGraph* g, int kind, ggml_type type, std::int64_t ne0, std::int64_t ne1, std::int64_t ne2, std::int64_t ne3,
                              std::initializer_list<ggml_tensor*> args, int i0, int i1, int i2, int i3, float f0, float f1)
    {
        g->inkling_descs.emplace_back();
        tsg_dsv4_fused_desc& d = g->inkling_descs.back();
        d.kind = kind;
        d.i0 = i0; d.i1 = i1; d.i2 = i2; d.i3 = i3;
        d.f0 = f0; d.f1 = f1;
        d.cuda_compute = tsg_inkling_cuda_compute;
        ggml_tensor* a[GGML_MAX_SRC];
        int n = 0;
        for (ggml_tensor* t : args)
            if (t != nullptr) a[n++] = t;   // optional operands come last
        ggml_tensor* out = ggml_custom_4d(g->ctx, type, ne0, ne1, ne2, ne3, a, n, tsg_dsv4_fused_cpu, 1, &d);
        g->inkling_nodes++;
        return out;
    }

    void open_cuda_qsa_selection(TsgGraph* g, const int* s, int ns, const std::int64_t* ip, int nip)
    {
        constexpr std::int64_t prefill_selected_cells = 1, direct_index = 2, decode_selected_cells = 4;
        if (ns != 6 || nip != 10) return;
        const auto selection = ip[9] & (prefill_selected_cells | decode_selected_cells);
        if (selection != prefill_selected_cells && selection != decode_selected_cells) return;
        const bool indexed_decode = selection == decode_selected_cells;
        if (g_backend_type != BACKEND_TYPE_CUDA || !g->host_moe.empty() || !g->tp_partials.empty() || g->replayable != indexed_decode
            || ip[0] != 4 || ip[1] < 1 || ip[1] > 512 || ip[7] != 256
            || ip[2] <= ip[1] * ip[0] || ip[2] > INT_MAX || !tsg_dsv4_cuda_supports_native_bf16(graph_backend(g))
            || inkling_backend() == nullptr)
            return;
        ggml_tensor *q = node_at(g, s[2]), *k = node_at(g, s[3]), *v = node_at(g, s[4]), *pos = node_at(g, s[5]);
        if (!f32_contiguous(q) || q->ne[0] != 256 || q->ne[1] != ip[5]
            || (indexed_decode ? q->ne[2] != 1 : q->ne[2] <= 16 || q->ne[2] > 65535)
            || q->ne[3] != 1 || q->view_offs % 16 != 0 || pos == nullptr || pos->type != GGML_TYPE_I64
            || !ggml_is_contiguous(pos) || ggml_nelements(pos) != q->ne[2] || ip[6] < 1 || ip[6] > 65535
            || ip[5] % ip[6] != 0 || ip[5] / ip[6] > 16)
            return;
        if (indexed_decode)
        {
            // Shorter windows can benefit from avoiding the dense mask and pooled-key copy too.
            const char* short_window = ip[2] < 8192 ? std::getenv("TS_GGML_CUDA_QSA_SHORT_DECODE_WINDOW") : nullptr;
            const int minimum_window = short_window != nullptr && std::strcmp(short_window, "1") == 0 ? 4096 : 8192;
            if (ip[2] < minimum_window || ip[5] / ip[6] != 8) return;
        }
        for (const ggml_tensor* cache : {k, v})
            if (cache == nullptr || cache->type != GGML_TYPE_F16 || !ggml_is_contiguous(cache) || cache->view_offs % 16 != 0
                || cache->ne[0] != 256 || cache->ne[1] < ip[2] || cache->ne[1] > INT_MAX
                || cache->ne[2] != ip[6] || cache->ne[3] != 1)
                return;
        if (k->ne[1] != v->ne[1]) return;
        static const bool decode_index_enabled = [] {
            const char* option = std::getenv("TS_GGML_CUDA_QSA_DECODE_DIRECT_SCORE");
            return option != nullptr && std::strcmp(option, "1") == 0;
        }();
        g->qsa_selected = {static_cast<int>(g->open_regions.size()) + 1, static_cast<int>(ip[2]), static_cast<int>(ip[1]),
            indexed_decode, q, k, v, pos, indexed_decode && ip[3] == 128 && ip[4] == 4
                && (decode_index_enabled || (ip[9] & direct_index) != 0)};
    }

    ggml_tensor* try_cuda_qsa_index_scores(TsgGraph* g, ggml_tensor* query, ggml_tensor* gathered,
                                         ggml_tensor* weights, ggml_tensor* visibility)
    {
        const auto& r = g->qsa_selected;
        if (!r.direct_index || r.depth != static_cast<int>(g->open_regions.size()))
            return nullptr;
        const int64_t pools = (static_cast<int64_t>(r.window) + 3) / 4, rows = r.q->ne[2];
        if (!f32_contiguous(query) || query->ne[0] != 128 || query->ne[1] != 4 || query->ne[2] != rows
            || query->ne[3] != 1 || query->view_offs % sizeof(float) != 0
            || !f32_contiguous(weights) || weights->ne[0] != 4 || weights->ne[1] != rows
            || weights->ne[2] != 1 || weights->ne[3] != 1 || weights->view_offs % sizeof(float) != 0
            || visibility == nullptr || visibility->type != GGML_TYPE_F16 || !ggml_is_contiguous(visibility)
            || visibility->ne[0] != pools || visibility->ne[1] != rows || visibility->ne[2] != 1 || visibility->ne[3] != 1
            || visibility->view_offs % sizeof(uint16_t) != 0
            || gathered == nullptr || gathered->op != GGML_OP_RESHAPE || gathered->type != GGML_TYPE_F32
            || gathered->ne[0] != 128 || gathered->ne[1] != 1 || gathered->ne[2] != pools || gathered->ne[3] != 1)
            return nullptr;
        ggml_tensor* gather = gathered->src[0];
        if (gather == nullptr || gather->op != GGML_OP_GET_ROWS || gather->ne[0] != 128 || gather->ne[1] != pools
            || gather->ne[2] != 1 || gather->ne[3] != 1)
            return nullptr;
        ggml_tensor* key_rows = gather->src[1], *key_cache = gather->src[0];
        if (key_rows == nullptr || key_rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(key_rows)
            || key_rows->ne[0] != pools || key_rows->ne[1] != 1 || key_rows->ne[2] != 1 || key_rows->ne[3] != 1
            || key_rows->view_offs % sizeof(int32_t) != 0
            || key_cache == nullptr || key_cache->type != GGML_TYPE_F16 || key_cache->ne[0] != 128 || key_cache->ne[1] < 1
            || key_cache->ne[2] != 1 || key_cache->ne[3] != 1 || key_cache->nb[0] != sizeof(uint16_t)
            || key_cache->nb[1] < 128 * sizeof(uint16_t) || key_cache->nb[1] % 16 != 0 || key_cache->view_offs % 16 != 0)
            return nullptr;

        ggml_tensor* scores = inkling_node(g, TSG_CUDA_QSA_INDEX_SCORES, GGML_TYPE_F32, pools, rows, 1, 1,
            {query, key_cache, key_rows, weights, visibility});
        g->inkling_descs.back().cuda_compute = tsg_qsa_selected_cuda_compute;
        ggml_set_name(scores, "tsg_qsa_index_scores");
        return scores;
    }

    ggml_tensor* try_cuda_prefill_index_bf16(TsgGraph* g, ggml_tensor* query, ggml_tensor* key,
                                              ggml_tensor* weights, ggml_tensor* visibility)
    {
        if (g_backend_type != BACKEND_TYPE_CUDA || g->replayable || !g->host_moe.empty() || !g->tp_partials.empty()
            || !f32_contiguous(query) || query->ne[0] != 128 || query->ne[1] != 4
            || query->ne[2] < 32 || query->ne[2] > 65535 || query->ne[3] != 1 || query->view_offs % 16 != 0)
            return nullptr;
        const char* option = std::getenv("TS_GGML_CUDA_PREFILL_INDEX_BF16");
        if (option == nullptr || std::strcmp(option, "1") != 0)
            return nullptr;

        const int64_t rows = query->ne[2];
        if (key == nullptr || key->type != GGML_TYPE_F16 || key->ne[0] != 128 || key->ne[1] != 1
            || key->ne[2] < 1024 || key->ne[2] > INT_MAX - 64 || key->ne[3] != 1
            || key->nb[0] != sizeof(uint16_t) || key->nb[2] < 128 * sizeof(uint16_t)
            || key->nb[2] % 32 != 0 || key->view_offs % 32 != 0
            || !f32_contiguous(weights) || weights->ne[0] != 4 || weights->ne[1] != rows
            || weights->ne[2] != 1 || weights->ne[3] != 1 || weights->view_offs % sizeof(float) != 0
            || visibility == nullptr || visibility->type != GGML_TYPE_F16 || !ggml_is_contiguous(visibility)
            || visibility->ne[0] != key->ne[2] || visibility->ne[1] != rows
            || visibility->ne[2] != 1 || visibility->ne[3] != 1 || visibility->view_offs % sizeof(uint16_t) != 0)
            return nullptr;

        ggml_backend_t backend = graph_backend(g);
        if (backend == nullptr || !tsg_dsv4_cuda_supports_native_bf16(backend) || inkling_backend() == nullptr)
            return nullptr;
        auto* q_bf16 = ggml_cast(g->ctx, query, GGML_TYPE_BF16);
        auto* k_bf16 = ggml_cast(g->ctx, key, GGML_TYPE_BF16);
        if (!ggml_backend_supports_op(backend, q_bf16) || !ggml_backend_supports_op(backend, k_bf16))
            return nullptr;
        auto* score = inkling_node(g, TSG_CUDA_QSA_PREFILL_INDEX_BF16, GGML_TYPE_F32, key->ne[2], rows, 1, 1,
            {q_bf16, k_bf16, weights, visibility});
        auto* desc = &g->inkling_descs.back();
        desc->cuda_compute = tsg_qsa_selected_cuda_compute;
        g->causal_readers.emplace_back(visibility, desc);
        ggml_set_name(score, "tsg_qsa_prefill_index_bf16");
        return score;
    }

    ggml_tensor* try_cuda_qsa_selected_attention(TsgGraph* g, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v,
                                                ggml_tensor* mask, float scale, ggml_prec precision, std::int64_t width)
    {
        const auto& r = g->qsa_selected;
        if (r.depth != static_cast<int>(g->open_regions.size()) || mask == nullptr || mask->op != GGML_OP_TOP_K_MASK
            || mask->type != GGML_TYPE_F16 || mask->ne[0] != r.window || mask->ne[1] != r.q->ne[2]
            || mask->ne[2] != 1 || mask->ne[3] != 1 || !std::isfinite(scale)
            || q->op != GGML_OP_PERMUTE || q->src[0] != r.q || q->ne[2] != r.q->ne[1]
            || ggml_get_op_params_i32(q, 0) != 0 || ggml_get_op_params_i32(q, 1) != 2
            || ggml_get_op_params_i32(q, 2) != 1 || ggml_get_op_params_i32(q, 3) != 3
            || k->ne[1] != r.window || v->ne[1] != r.window)
            return nullptr;
        auto is_cache_prefix = [](const ggml_tensor* window, const ggml_tensor* cache) {
            if (window->op == GGML_OP_CONT) window = window->src[0];
            return window == cache || (window->view_src == cache && window->view_offs == 0
                && window->ne[0] == cache->ne[0] && window->ne[2] == cache->ne[2] && window->ne[3] == cache->ne[3]
                && window->nb[1] == cache->nb[1] && window->nb[2] == cache->nb[2]);
        };
        if (!is_cache_prefix(k, r.k) || !is_cache_prefix(v, r.v)) return nullptr;
        ggml_tensor *picks = mask->src[1], *scores = mask->src[2], *blocks = mask->src[3], *tail = mask->src[4];
        const auto rows = r.q->ne[2];
        if (picks == nullptr || picks->type != GGML_TYPE_I32 || picks->nb[0] != sizeof(int32_t) || picks->ne[0] != r.picks
            || picks->ne[1] != rows || picks->ne[2] != 1 || picks->ne[3] != 1 || !f32_contiguous(scores)
            || scores->ne[0] != (static_cast<int64_t>(r.window) + 3) / 4 || scores->ne[1] != rows
            || scores->ne[2] != 1 || scores->ne[3] != 1
            || blocks == nullptr || blocks->ne[0] != 4 || tail == nullptr || tail->ne[0] != 3 || tail->ne[1] != rows)
            return nullptr;
        const int capacity = r.picks * 4 + 3;
        if (r.indexed_decode && width != capacity) return nullptr;
        const int stride = r.indexed_decode ? GGML_PAD(capacity, kFlashAttnKvStride) : capacity;
        const int prior_inkling_nodes = g->inkling_nodes;
        const bool ranks_scores = r.picks == 512 && top_k_of(picks, scores);
        // The block-per-row selector pays off once the FP32 score matrix reaches 64 MiB.
        constexpr int64_t minimum_score_elements = 16 * 1024 * 1024;
        const bool large_selection = !r.indexed_decode && rows >= 256 && scores->ne[0] >= 4096 &&
            rows * scores->ne[0] >= minimum_score_elements;
        const char* prefill_top_k = ranks_scores && large_selection ? std::getenv("TS_GGML_CUDA_QSA_PREFILL_TOP_K") : nullptr;
        const char* decode_top_k = ranks_scores && r.indexed_decode ? std::getenv("TS_GGML_CUDA_QSA_DECODE_STABLE_TOP_K") : nullptr;
        ggml_tensor* selected;
        if (decode_top_k != nullptr && std::strcmp(decode_top_k, "1") == 0
            && tsg_qsa_decode_stable_top_k_supported(graph_backend(g), scores->ne[0]))
            selected = inkling_node(g, TSG_CUDA_QSA_DECODE_STABLE_TOP_K, GGML_TYPE_I32, stride, 1, 1, 1,
                {scores, r.positions}, stride, r.window);
        else if (prefill_top_k != nullptr && std::strcmp(prefill_top_k, "1") == 0)
            selected = inkling_node(g, TSG_CUDA_QSA_PREFILL_TOP_K, GGML_TYPE_I32, stride + 1, rows, 1, 1,
                {scores, r.positions}, stride, r.window);
        else
            selected = inkling_node(g, TSG_CUDA_QSA_COMPACT, GGML_TYPE_I32, stride + !r.indexed_decode, rows, 1, 1,
                {picks, scores, r.positions}, stride, r.window, r.indexed_decode ? 1 : 0);
        g->inkling_descs.back().cuda_compute = tsg_qsa_selected_cuda_compute;
        if (r.indexed_decode)
        {
            // The indexed MMA accepts one sorted list per query slice. It consumes a compact F16 mask and
            // uses its ordinary stream-K launch; both operands have fixed shapes for graph replay.
            auto* indexed_mask = inkling_node(g, TSG_CUDA_QSA_DECODE_MASK, GGML_TYPE_F16, stride, 1, 1, 1, {selected});
            g->inkling_descs.back().cuda_compute = tsg_qsa_selected_cuda_compute;
            auto* out = ggml_flash_attn_ext_rows(g->ctx, q, r.k, r.v, indexed_mask, selected, scale, 0.0f, 0.0f);
            if (precision != GGML_PREC_UNDEFINED) ggml_prec_set_acc(out, precision);
            if (ggml_backend_supports_op(graph_backend(g), out)) return out;
            g->inkling_nodes = prior_inkling_nodes;
            return nullptr;
        }
        auto* out = inkling_node(g, TSG_CUDA_QSA_PREFILL_ATTN, GGML_TYPE_F32, 256, r.q->ne[1], rows, 1,
            {r.q, r.k, r.v, selected}, stride, 0, 0, 0, scale);
        g->inkling_descs.back().cuda_compute = tsg_qsa_selected_cuda_compute;
        return out;
    }

    bool try_serve_shared_expert_overlap(TsgGraph* g, int kind, const int* src, int count,
                                         std::vector<ggml_tensor*>& results)
    {
        if (kind != FUSED_SHARED_EXPERT_FORK && kind != FUSED_SHARED_EXPERT_JOIN) return false;
        if (g_backend_type != BACKEND_TYPE_CUDA || !g->replayable) return false;
        static const bool generic_enabled = [] {
            const char* generic = std::getenv("TS_GGML_CUDA_SHARED_EXPERT_OVERLAP");
            return generic != nullptr && std::strcmp(generic, "1") == 0;
        }();
        static const bool legacy_enabled = [] {
            const char* legacy = std::getenv("TS_Q4E_CUDA_MOE_OVERLAP");
            return legacy != nullptr && std::strcmp(legacy, "1") == 0;
        }();
        if (!generic_enabled && !legacy_enabled) return false;
        if (kind == FUSED_SHARED_EXPERT_JOIN)
        {
            if (count != 3) return false;
            ggml_tensor* shared = node_at(g, src[0]);
            auto pending = g->shared_expert_forks.find(shared);
            if (pending == g->shared_expert_forks.end()) return false;
            ggml_tensor* args[] = { node_at(g, src[1]), node_at(g, src[2]) };
            if (args[0] == nullptr || args[1] == nullptr || shared->src[0] == nullptr || shared->src[0]->src[0] != args[1])
                throw std::runtime_error("graph builder: shared expert join must retain the fork's input and the routed result");
            auto& desc = g->inkling_descs.emplace_back();
            desc.kind = TSG_SHARED_EXPERT_JOIN;
            desc.object = pending->second;
            desc.cuda_compute = tsg_shared_expert_overlap_compute;
            ggml_tensor* join = ggml_custom_inplace(g->ctx, shared, args, 2, tsg_dsv4_fused_cpu, 1, &desc);
            g->inkling_nodes++;
            g->shared_expert_forks.erase(pending);
            results = { join };
            return true;
        }

        if (count != 4 || tsg::multi_device_live() || inkling_backend() == nullptr) return false;
        ggml_tensor *x = node_at(g, src[0]), *gate = node_at(g, src[1]), *up = node_at(g, src[2]), *down = node_at(g, src[3]);
        constexpr std::int64_t hidden = 2048, ff = 512;
        if (!f32_contiguous(x) || x->ne[0] != hidden || x->ne[2] != 1 || x->ne[3] != 1 || gate == nullptr) return false;
        const std::int64_t rows = x->ne[1];
        const ggml_type format = gate->type;
        const bool bf16 = format == GGML_TYPE_BF16 && rows >= 9 && rows <= 16;
        const bool q8 = format == GGML_TYPE_Q8_0 && generic_enabled && rows == 1;
        if (!bf16 && !q8) return false;
        auto matrix = [format](const ggml_tensor* w, std::int64_t in, std::int64_t out) {
            return w != nullptr && w->type == format && w->ne[0] == in && w->ne[1] == out
                && w->ne[2] == 1 && w->ne[3] == 1 && ggml_is_contiguous(w);
        };
        if (!matrix(gate, hidden, ff) || !matrix(up, hidden, ff) || !matrix(down, ff, hidden)) return false;
        if (g->shared_expert_overlap == nullptr)
            g->shared_expert_overlap = tsg_shared_expert_overlap_new(graph_backend(g));
        if (g->shared_expert_overlap == nullptr) return false;
        void* branch = tsg_shared_expert_overlap_add(g->shared_expert_overlap, x, gate, up, down);
        if (branch == nullptr) return false;

        const std::int64_t scratch_rows = (3 * ff * rows + hidden - 1) / hidden;
        ggml_tensor* fork = inkling_node(g, TSG_SHARED_EXPERT_FORK, GGML_TYPE_F32, hidden, rows + scratch_rows, 1, 1,
                                         { x, gate, up, down });
        auto& desc = g->inkling_descs.back();
        desc.object = branch;
        desc.cuda_compute = tsg_shared_expert_overlap_compute;
        ggml_tensor* shared = ggml_view_2d(g->ctx, fork, hidden, rows, fork->nb[1], 0);
        g->shared_expert_forks.emplace(shared, branch);
        results = { shared };
        return true;
    }

    bool try_serve_shared_expert_gate(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip,
                                      std::vector<ggml_tensor*>& results)
    {
        if (kind != FUSED_SHARED_EXPERT_GATE || ns != 4 || !g->replayable || g_backend_type != BACKEND_TYPE_CUDA)
            return false;
        const char* legacy = std::getenv("TS_GGML_CUDA_SHARED_EXPERT_GATE");
        const char* c1 = nip == 1 && ip != nullptr && ip[0] == 1 ? std::getenv("TS_GGML_CUDA_C1_SHARED_EXPERT_GATE") : nullptr;
        const bool allow_legacy = legacy != nullptr && std::strcmp(legacy, "1") == 0;
        const bool allow_exact = c1 != nullptr && std::strcmp(c1, "1") == 0;
        if ((!allow_legacy && !allow_exact) || inkling_backend() == nullptr) return false;
        ggml_tensor* routed = node_at(g, s[0]);
        ggml_tensor* shared = node_at(g, s[1]);
        ggml_tensor* x = node_at(g, s[2]);
        ggml_tensor* weight = node_at(g, s[3]);
        if (!f32_contiguous(routed) || !f32_contiguous(shared) || !f32_contiguous(x) || !f32_contiguous(weight))
            return false;
        const int64_t hidden = x->ne[0], rows = x->ne[1];
        if (hidden < 512 || hidden > 8192 || rows < 1 || rows > 16 || x->ne[2] != 1 || x->ne[3] != 1 ||
            !ggml_are_same_shape(x, routed) || !ggml_are_same_shape(x, shared) ||
            weight->ne[0] != hidden || ggml_nelements(weight) != hidden)
            return false;
        const Leaf* leaf = allow_exact ? leaf_of(g, weight) : nullptr;
        const bool exact = allow_exact && hidden == 2048 && rows == 1 && x->view_offs % (2 * sizeof(float)) == 0
            && leaf != nullptr && leaf->role == LEAF_WEIGHT && !leaf->host_only && !row_invariant(g)
            && g->backend_fusions && !g->wide_token_products && g->host_moe.empty() && g->tp_partials.empty()
            && !tsg::multi_device_live() && tsg_shared_expert_gate_exact_c1_supported(graph_backend(g));
        if (!exact && !allow_legacy) return false;
        results = { inkling_node(g, TSG_SHARED_EXPERT_GATE, GGML_TYPE_F32, hidden, rows, 1, 1,
            { routed, shared, x, weight }, exact ? 1 : 0) };
        return true;
    }

    // Inkling 2's regions (GraphFusion.Inkling*, but attention) as fused nodes on ggml_cuda; false runs the region's ops (another
    // backend, a shape the kernels do not take, or a kind TS_INKLING_FUSED leaves out).
    bool try_serve_inkling_stage(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip, const float* fp, int nfp,
                           std::vector<ggml_tensor*>& results)
    {
        if (kind < FUSED_INKLING_CLIP || kind > FUSED_INKLING_REL_TABLE) return false;
        if (g_backend_type != BACKEND_TYPE_CUDA) return false;
        if ((inkling_fused_mask() & (1u << (kind - FUSED_INKLING_CLIP))) == 0) return false;
        if (inkling_backend() == nullptr) return false;
        std::vector<ggml_tensor*> in(static_cast<std::size_t>(ns));
        for (int i = 0; i < ns; i++)
        {
            in[static_cast<std::size_t>(i)] = node_at(g, s[i]);
            if (in[static_cast<std::size_t>(i)] == nullptr) return false;
        }
        switch (kind)
        {
        case FUSED_INKLING_CLIP:
        {
            if (ns < 1 || nip < 1 || nfp < 1) return false;
            ggml_tensor* x = in[0];
            ggml_tensor* w = ip[0] != 0 ? (ns > 1 ? in[1] : nullptr) : nullptr;
            // x's heads contiguous within a row, its rows at any stride (a packed product's slice).
            if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->nb[1] != x->ne[0] * sizeof(float) || x->nb[2] % sizeof(float) != 0
                || x->ne[3] != 1 || x->ne[0] > 4096)
                return false;
            if (ip[0] != 0 && (w == nullptr || !f32_contiguous(w) || w->ne[0] != x->ne[0] || ggml_nelements(w) != x->ne[0] * x->ne[1]))
                return false;
            results = { inkling_node(g, TSG_INKLING_CLIP, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], 1, { x, w }, 0, 0, 0, 0, fp[0]) };
            return true;
        }
        case FUSED_INKLING_CONV:
        {
            if (ns < 3 || nip < 1 || nfp < 1) return false;
            ggml_tensor *x = in[0], *win = in[1], *kern = in[2];
            // ip[1] = 1: a verify window's convolution, whose last input is the history [taps - 1 + rows, channels] it writes.
            const bool verify = nip > 1 && ip[1] == 1;
            ggml_tensor* dyn = ip[0] > 0 ? (ns > 3 ? in[3] : nullptr) : nullptr;
            ggml_tensor* hist = verify ? in[ns - 1] : nullptr;
            if (verify && ns != (ip[0] > 0 ? 5 : 4)) return false;
            const std::int64_t channels = x->ne[0], count = x->ne[1], taps = kern->ne[0];
            if (verify && (hist->type != GGML_TYPE_F32 || !ggml_is_contiguous(hist) || hist->ne[0] != taps - 1 + count || hist->ne[1] != channels))
                return false;
            // x and the dynamic taps: their rows at any stride (a packed product's slices).
            auto rows_strided = [](const ggml_tensor* t) { return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->nb[1] % sizeof(float) == 0; };
            if (!rows_strided(x) || x->ne[2] != 1 || x->ne[3] != 1 || !f32_contiguous(kern) || kern->ne[1] != channels || taps < 2 || taps > 8)
                return false;
            if (win->type != GGML_TYPE_F32 || !ggml_is_contiguous(win) || win->ne[0] != taps - 1 || win->ne[1] != channels) return false;
            if (ip[0] > 0 && (dyn == nullptr || !rows_strided(dyn) || dyn->ne[0] != taps * ip[0] || dyn->ne[1] != count || channels % ip[0] != 0))
                return false;
            results = { inkling_node(g, TSG_INKLING_CONV, GGML_TYPE_F32, channels, count, 1, 1, { x, win, kern, dyn, hist },
                                     static_cast<int>(ip[0]), verify ? 1 : 0, 0, 0, fp[0]) };
            return true;
        }
        case FUSED_INKLING_MIX:
        {
            if (ns != 2 || nfp < 2) return false;
            ggml_tensor *st = in[0], *q = in[1];
            if (st->type != GGML_TYPE_F32 || st->nb[0] != sizeof(float) || st->ne[3] != 1 || st->ne[1] < 1 || st->ne[1] > 8) return false;
            if (!f32_contiguous(q) || q->ne[0] != st->ne[0]) return false;
            const std::int64_t queries = ggml_nelements(q) / q->ne[0];
            if (queries < 1 || queries > 4 || st->ne[1] * queries > 32) return false;
            // The partial sums (rows x 256-wide chunks x (n + n queries) floats, tsg_cuda_inkling_fused.cu) live past the result.
            const std::int64_t h = st->ne[0], rows = st->ne[2], chunks = (h + 255) / 256;
            const std::int64_t partial = rows * chunks * (st->ne[1] + st->ne[1] * queries);
            const std::int64_t extra = (partial + h * queries - 1) / (h * queries);
            ggml_tensor* node = inkling_node(g, TSG_INKLING_MIX, GGML_TYPE_F32, h, queries, rows + extra, 1, { st, q }, 0, 0, 0, 0, fp[0], fp[1]);
            results = { ggml_view_3d(g->ctx, node, h, queries, rows, node->nb[1], node->nb[2], 0) };
            return true;
        }
        case FUSED_INKLING_CONTROL:
        {
            if (ns != 5 || nfp < 1) return false;
            ggml_tensor *x = in[0], *m = in[1], *down = in[2], *gain = in[3], *forget = in[4];
            for (ggml_tensor* t : { x, m, down, gain, forget })
                if (!f32_contiguous(t)) return false;
            const std::int64_t h = x->ne[0], rows = x->ne[1], rank = down->ne[1];
            if (x->ne[2] != 1 || m->ne[0] != h || m->ne[1] != rows || down->ne[0] != 2 * h || gain->ne[0] != rank || gain->ne[1] != h
                || forget->ne[0] != rank || forget->ne[1] != h)
                return false;
            // The controller's rank values a row (g) live past the result, in the node's own tail; a prompt chunk's (16 rows
            // and more) the down product's partials, [ceil(h / 256)][rows][2 rank + 2].
            const std::int64_t words = rows >= 16 ? (h + 255) / 256 * rows * (2 * rank + 2) + rank * rows : rank * rows;
            const std::int64_t extra = (words + h - 1) / h;
            ggml_tensor* node = inkling_node(g, TSG_INKLING_CONTROL, GGML_TYPE_F32, h, rows + extra, 1, 1, { x, m, down, gain, forget },
                                             0, 0, 0, 0, fp[0]);
            results = { ggml_view_2d(g->ctx, node, h, rows, node->nb[1], 0) };
            return true;
        }
        case FUSED_INKLING_ROUTE:
        {
            if (ns != 2 || nip < 1 || nfp < 1) return false;
            ggml_tensor *logits = in[0], *bias = in[1];
            const std::int64_t experts = logits->ne[0], rows = logits->ne[1], top = ip[0];
            if (!f32_contiguous(logits) || logits->ne[2] != 1 || experts > 1024 || !f32_contiguous(bias) || ggml_nelements(bias) != experts
                || top < 1 || top > 32 || top > experts)
                return false;
            ggml_tensor* ids = inkling_node(g, TSG_INKLING_ROUTE_IDS, GGML_TYPE_I32, top, rows, 1, 1, { logits, bias }, static_cast<int>(top));
            ggml_tensor* weights = inkling_node(g, TSG_INKLING_ROUTE_WEIGHTS, GGML_TYPE_F32, 1, top, rows, 1, { logits, ids },
                                                static_cast<int>(top), 0, 0, 0, fp[0]);
            results = { ids, weights };
            return true;
        }
        case FUSED_INKLING_SITU:
        {
            if ((ns != 1 && ns != 2) || nfp < 2) return false;
            ggml_tensor* gu = in[0];
            if (!f32_contiguous(gu) || gu->ne[0] % 2 != 0) return false;
            if (ns == 2)
            {
                // One outer scale a route vector (NVFP4 experts).
                ggml_tensor* scale = in[1];
                if (!f32_contiguous(scale) || ggml_nelements(scale) != gu->ne[1] * gu->ne[2] * gu->ne[3]) return false;
                results = { inkling_node(g, TSG_INKLING_SITU, GGML_TYPE_F32, gu->ne[0] / 2, gu->ne[1], gu->ne[2], gu->ne[3], { gu, scale },
                                         0, 0, 0, 0, fp[0], fp[1]) };
                return true;
            }
            results = { inkling_node(g, TSG_INKLING_SITU, GGML_TYPE_F32, gu->ne[0] / 2, gu->ne[1], gu->ne[2], gu->ne[3], { gu }, 0, 0, 0, 0,
                                     fp[0], fp[1]) };
            return true;
        }
        case FUSED_INKLING_EXPERT_SUM:
        {
            if (ns != 2) return false;
            ggml_tensor *down = in[0], *weights = in[1];
            if (!f32_contiguous(down) || down->ne[3] != 1 || !f32_contiguous(weights) || weights->ne[0] != 1 || weights->ne[1] != down->ne[1]
                || weights->ne[2] != down->ne[2])
                return false;
            results = { inkling_node(g, TSG_INKLING_EXPERT_SUM, GGML_TYPE_F32, down->ne[0], down->ne[2], 1, 1, { down, weights }) };
            return true;
        }
        case FUSED_INKLING_REL_TABLE:
        {
            if (ns != 2) return false;
            ggml_tensor *w = in[0], *r = in[1];
            const std::int64_t rel = w->ne[0], width = w->ne[1];
            // The kernel's relative width is compile-time (Inkling 2's 16).
            if (!f32_contiguous(w) || w->ne[2] != 1 || rel != 16 || r->type != GGML_TYPE_F32
                || r->nb[0] != sizeof(float)
                || r->ne[0] != rel || r->ne[3] != 1)
                return false;
            results = { inkling_node(g, TSG_INKLING_REL_TABLE, GGML_TYPE_F16, width, r->ne[1], r->ne[2], 1, { w, r }) };
            return true;
        }
        case FUSED_INKLING_DRAFT_PICK:
        {
            if (ns != 3 || nip < 1 || nfp < 1) return false;
            ggml_tensor *base = in[0], *fold = in[1], *bias = in[2];
            const std::int64_t padded = base->ne[0], lanes = base->ne[1], vocab = ip[0];
            if (base->type != GGML_TYPE_F32 || base->nb[0] != sizeof(float) || base->ne[2] != 1 || !f32_contiguous(fold)
                || fold->ne[0] != padded || fold->ne[1] != lanes || !f32_contiguous(bias) || ggml_nelements(bias) != padded
                || vocab < 1 || vocab > padded || lanes < 1)
                return false;
            ggml_tensor* pick = inkling_node(g, TSG_INKLING_PICK, GGML_TYPE_F32, lanes, 3, 1, 1, { base, fold, bias },
                                             static_cast<int>(vocab), 0, 0, 0, fp[0]);
            ggml_tensor* ids = inkling_node(g, TSG_INKLING_PICK_I32, GGML_TYPE_I32, lanes, 1, 1, 1, { pick });
            results = { ids, ggml_view_3d(g->ctx, pick, 1, 1, lanes, sizeof(float), sizeof(float), lanes * sizeof(float)),
                        ggml_view_2d(g->ctx, pick, 1, lanes, sizeof(float), 2 * lanes * sizeof(float)) };
            return true;
        }
        case FUSED_INKLING_CONV_BATCH:
        {
            if (nip < 5 || nfp < 1) return false;
            const int heads = static_cast<int>(ip[0]), verify = static_cast<int>(ip[1]), n = static_cast<int>(ip[2]);
            const int offset = static_cast<int>(ip[3]), hist = static_cast<int>(ip[4]);
            if (n < 1 || n > TSG_INKLING_CONV_BATCH_MAX || nip != 5 + n) return false;
            const int fixed = heads > 0 ? 3 : 2, per = verify ? 2 : 1;
            if (ns != fixed + per * n) return false;
            ggml_tensor *x = in[0], *kern = in[1], *dyn = heads > 0 ? in[2] : nullptr;
            const std::int64_t channels = x->ne[0], rows = x->ne[1], taps = kern->ne[0];
            if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->ne[2] != 1 || !f32_contiguous(kern) || kern->ne[1] != channels
                || taps - 1 != hist || taps > 8)
                return false;
            if (dyn != nullptr && (dyn->type != GGML_TYPE_F32 || dyn->nb[0] != sizeof(float) || dyn->ne[0] != taps * heads || dyn->ne[1] != rows))
                return false;
            g->inkling_conv_batches.emplace_back();
            tsg_inkling_conv_batch& b = g->inkling_conv_batches.back();
            b.n = n; b.offset = offset; b.hist = hist;
            std::int64_t at = 0;
            for (int s2 = 0; s2 < n; s2++)
            {
                b.count[s2] = static_cast<int>(ip[5 + s2]);
                b.first[s2] = static_cast<int>(at);
                at += b.count[s2];
                ggml_tensor* w = in[fixed + per * s2];
                ggml_tensor* h = verify ? in[fixed + per * s2 + 1] : nullptr;
                if (w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || w->ne[0] != hist || w->ne[1] < offset + channels) return false;
                if (h != nullptr && (h->type != GGML_TYPE_F32 || !ggml_is_contiguous(h)
                                     || ggml_nelements(h) < (offset + channels) * (hist + b.count[s2])))
                    return false;
                b.window[s2] = w;
                b.history[s2] = h;
            }
            if (at != rows) return false;
            // The node reads the sequences' leaves through its object, so the graph has to hold them itself: one too small for a device
            // copy (bind_leaf) lives in compute memory, and only what is in the graph is given any.
            for (int s2 = 0; s2 < n; s2++)
                for (ggml_tensor* leaf : { b.window[s2], b.history[s2] })
                    if (leaf != nullptr) keep_indirect_graph_leaf(g, leaf);
            ggml_tensor* node = inkling_node(g, TSG_INKLING_CONV_BATCH, GGML_TYPE_F32, channels, rows, 1, 1, { x, kern, dyn },
                                             heads, verify, 0, 0, fp[0]);
            g->inkling_descs.back().object = &b;
            results = { node };
            return true;
        }
        case FUSED_INKLING_EXPERTS:
        {
            if (ns != 3) return false;
            ggml_tensor *w = in[0], *x = in[1], *ids = in[2];
            // TS_INKLING_EXPERTS_ROWS: the most rows the kernel takes (default 32, 0: never); TS_INKLING_EXPERTS_MIN: the
            // fewest (default 2: one row's eight experts are each read once by ggml's kernel too).
            static const int most = []() { const char* e = std::getenv("TS_INKLING_EXPERTS_ROWS"); return e != nullptr ? std::atoi(e) : 32; }();
            static const int fewest = []() { const char* e = std::getenv("TS_INKLING_EXPERTS_MIN"); return e != nullptr ? std::atoi(e) : 2; }();
            if (!tsg_inkling_experts_supported(w->type) || x->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) return false;
            const std::int64_t k = w->ne[0], m = w->ne[1], experts = w->ne[2], used = ids->ne[0], rows = ids->ne[1];
            // A prompt chunk (more than 32 rows) on FP4 tensor cores where it can; else ggml's MMQ.
            // TS_INKLING_EXPERTS_FP4_MIN: the fewest rows that take it (default 33; tests take it lower).
            static const int fp4_min = []() { const char* e = std::getenv("TS_INKLING_EXPERTS_FP4_MIN"); return e != nullptr ? std::atoi(e) : 33; }();
            const bool fp4 = rows >= fp4_min && tsg_inkling_experts_fp4(w->type, k, m);
            if (rows < fewest || (!fp4 && (rows > most || rows > 32)) || k % 64 != 0 || experts > 1024 || used > 32 || w->ne[3] != 1) return false;
            if (w->nb[1] != ggml_row_size(w->type, k) || w->nb[2] != w->nb[1] * m) return false;
            if (x->ne[0] != k || x->ne[2] != rows || x->ne[3] != 1 || (x->ne[1] != 1 && x->ne[1] != used) || x->nb[0] != sizeof(float)) return false;
            if (ids->nb[0] != sizeof(std::int32_t) || ids->ne[2] != 1) return false;
            const std::int64_t bytes = fp4 ? tsg_inkling_experts_fp4_workspace_bytes(k, experts, used, rows, x->ne[1] * rows)
                                           : tsg_inkling_experts_workspace_bytes(k, experts, used, rows, x->ne[1] * rows);
            const std::int64_t extra = (bytes / static_cast<std::int64_t>(sizeof(float)) + m * used - 1) / (m * used);
            ggml_tensor* node = inkling_node(g, TSG_INKLING_EXPERTS, GGML_TYPE_F32, m, used, rows + extra, 1, { w, x, ids }, fp4 ? 1 : 0);
            results = { ggml_view_3d(g->ctx, node, m, used, rows, node->nb[1], node->nb[2], 0) };
            return true;
        }
        default:
            return false;
        }
    }

    bool cuda_hc_read_enabled()
    {
        static const bool enabled = [] {
            const char* opt = std::getenv("TS_GGML_CUDA_HC_READ");
            return opt != nullptr && std::strcmp(opt, "1") == 0;
        }();
        return enabled;
    }

    bool try_serve_hc_scatter(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip,
                              const float* fp, int nfp, std::vector<ggml_tensor*>& results)
    {
        using namespace tsg_hc_read;
        if (kind != FUSED_HC_SCATTER || g_backend_type != BACKEND_TYPE_CUDA || ns != 5 || nip < 2 || nfp < 1
            || ip[0] != hidden || ip[1] != groups || !cuda_hc_read_enabled())
            return false;
        static const bool enabled = [] {
            const char* opt = std::getenv("TS_GGML_CUDA_HC_PIPELINE");
            return opt != nullptr && std::strcmp(opt, "1") == 0;
        }();
        if (!enabled) return false;
        ggml_tensor* in[5];
        for (int i = 0; i < ns; ++i)
        {
            in[i] = node_at(g, s[i]);
            if (in[i] == nullptr || !ggml_is_contiguous(in[i]) || in[i]->ne[2] != 1 || in[i]->ne[3] != 1)
                return false;
            if (in[i]->type != (i == 4 ? GGML_TYPE_BF16 : GGML_TYPE_F32)) return false;
        }
        const auto rows = in[0]->ne[1];
        if (rows < min_rows || rows > max_rows || in[0]->ne[0] != width || in[1]->ne[0] != hidden || in[1]->ne[1] != rows
            || in[2]->ne[0] != groups || in[2]->ne[1] != rows || in[3]->ne[0] != width || in[3]->ne[1] != 1
            || in[4]->ne[0] != width || in[4]->ne[1] != groups
            || !tsg_hc_read::supported(graph_backend(g)) || inkling_backend() == nullptr)
            return false;
        ggml_tensor* node = inkling_node(g, scatter_kind, GGML_TYPE_F32, scatter_buffer_floats, 1, 1, 1,
            { in[0], in[1], in[2], in[3], in[4] }, static_cast<int>(rows), 0, 0, 0, fp[0]);
        g->inkling_descs.back().cuda_compute = tsg_hc_read::compute;
        ggml_tensor* stream = ggml_view_2d(g->ctx, node, width, rows, width * sizeof(float), 0);
        g->hc_prepared_streams.emplace(stream, node);
        results = { stream };
        return true;
    }

    bool hc_ops_disabled();

    bool try_serve_hc_prefill_norm(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip,
                                  const float* fp, int nfp, std::vector<ggml_tensor*>& results)
    {
        using namespace tsg_hc_read;
        if ((kind != FUSED_HC_SCATTER && kind != FUSED_HC_NORM) || g_backend_type != BACKEND_TYPE_CUDA
            || ns != (kind == FUSED_HC_SCATTER ? 4 : 2) || nip < 2 || nfp < 1 || ip[0] != hidden || ip[1] != groups
            || !std::isfinite(fp[0]) || fp[0] <= 0.0f)
            return false;
        static const bool prefill_enabled = [] {
            const char* opt = std::getenv("TS_GGML_CUDA_HC_PREFILL_NORM");
            return opt == nullptr || std::strcmp(opt, "0") != 0;
        }();
        if (hc_ops_disabled()) return false;
        ggml_tensor* residual = node_at(g, s[0]);
        if (residual == nullptr) return false;
        if (kind == FUSED_HC_NORM)
        {
            auto it = g->hc_prefill_norms.find(residual);
            if (it == g->hc_prefill_norms.end() || it->second.gamma != node_at(g, s[1]) || it->second.eps != fp[0])
                return false;
            results = { it->second.normalized };
            return true;
        }

        ggml_tensor* block = node_at(g, s[1]);
        ggml_tensor* inject = node_at(g, s[2]);
        ggml_tensor* gamma = node_at(g, s[3]);
        if (!f32_contiguous(residual) || !f32_contiguous(block) || !f32_contiguous(inject) || !f32_contiguous(gamma))
            return false;
        const auto rows = residual->ne[1];
        if (rows == 1)
        {
            const char* option = std::getenv("TS_GGML_CUDA_HC_DECODE_SCATTER_NORM");
            if (option == nullptr || std::strcmp(option, "1") != 0 || !g->replayable || g->wide_token_products
                || row_invariant(g) || !g->host_moe.empty() || !g->tp_partials.empty()
                || tsg::multi_device_live()
                || !thin_q6_up_supported(graph_backend(g))) return false;
        }
        else if (!prefill_enabled || rows < min_prefill_rows || rows > max_prefill_rows) return false;
        if (residual->ne[0] != width || block->ne[0] != hidden
            || block->ne[1] != rows || inject->ne[0] != groups || inject->ne[1] != rows || gamma->ne[0] != width || gamma->ne[1] != 1
            || residual->view_offs % 16 != 0 || block->view_offs % 16 != 0 || gamma->view_offs % 16 != 0
            || residual->ne[2] != 1 || residual->ne[3] != 1 || block->ne[2] != 1 || block->ne[3] != 1
            || inject->ne[2] != 1 || inject->ne[3] != 1 || gamma->ne[2] != 1 || gamma->ne[3] != 1
            || !tsg_hc_read::supported(graph_backend(g)) || inkling_backend() == nullptr)
            return false;

        ggml_tensor* node = inkling_node(g, prefill_norm_kind, GGML_TYPE_F32, width, rows * 2, 1, 1,
            { residual, block, inject, gamma }, static_cast<int>(rows), 0, 0, 0, fp[0]);
        g->inkling_descs.back().cuda_compute = tsg_hc_read::compute;
        ggml_tensor* streams = ggml_view_2d(g->ctx, node, width, rows, node->nb[1], 0);
        ggml_tensor* normalized = ggml_view_2d(g->ctx, node, width, rows, node->nb[1], rows * node->nb[1]);
        g->hc_prefill_norms.emplace(streams, TsgGraph::HcPrefillNorm{gamma, normalized, fp[0]});
        results = { streams };
        return true;
    }

    // TS_Q4E_CUDA_GDN_Q5_MATVEC (on by default) and TS_Q4E_CUDA_GDN_C1_BATCH (off by default), read as
    // Qwen4ExpCudaDecodeOptions reads them on the managed side: "1" on, "0" off, unset or empty the default; any other value
    // warns once and keeps the default. Read at each graph build, as the tests that compare the two arms set the variable
    // between builds.
    bool qwen4_cuda_decode_option(const char* name, bool default_on)
    {
        const char* e = std::getenv(name);
        if (e == nullptr || e[0] == '\0') return default_on;
        if (std::strcmp(e, "1") == 0) return true;
        if (std::strcmp(e, "0") == 0) return false;
        static std::mutex s_mutex;
        static std::unordered_set<std::string> s_warned;
        std::lock_guard<std::mutex> lock(s_mutex);
        if (s_warned.insert(name).second)
        {
            std::fprintf(stderr, "[qwen4exp] WARNING: %s=%s is not 0 or 1; it stays %s (the default). Set %s=%s to turn it %s.\n",
                name, e, default_on ? "on" : "off", name, default_on ? "0" : "1", default_on ? "off" : "on");
            std::fflush(stderr);
        }
        return default_on;
    }

    bool try_serve_gdn_shared_projection(TsgGraph* g, int kind, const int* s, int ns, int nip, int nfp,
                                         std::vector<ggml_tensor*>& results)
    {
        if (kind != FUSED_SHARED_GDN_DECODE_PROJECTIONS || ns != 3 || nip != 0 || nfp != 0 ||
            g_backend_type != BACKEND_TYPE_CUDA || !g->replayable || g->wide_token_products || row_invariant(g) ||
            tsg::multi_device_live() || !g->host_moe.empty() || !g->tp_partials.empty()) return false;
        const char* enabled = std::getenv("TS_Q4E_CUDA_SHARE_GDN_ACTIVATION");
        const bool use_q5_matvec = qwen4_cuda_decode_option("TS_Q4E_CUDA_GDN_Q5_MATVEC", true);
        if (!use_q5_matvec && (enabled == nullptr || std::strcmp(enabled, "1") != 0)) return false;

        using namespace tsg_gdn_shared_projection;
        auto* input = node_at(g, s[0]);
        auto* qkv = node_at(g, s[1]);
        auto* beta = node_at(g, s[2]);
        const auto weight_matches = [&](ggml_tensor* weight, ggml_type type, int channels) {
            const Leaf* leaf = leaf_of(g, weight);
            return leaf != nullptr && leaf->role == LEAF_WEIGHT && !leaf->host_only && weight->type == type &&
                ggml_is_contiguous(weight) && weight->ne[0] == hidden && weight->ne[1] == channels &&
                weight->ne[2] == 1 && weight->ne[3] == 1;
        };
        if (!f32_contiguous(input) || input->ne[0] != hidden || input->ne[1] != 1 || input->ne[2] != 1 || input->ne[3] != 1 ||
            !weight_matches(qkv, GGML_TYPE_Q5_K, qkv_channels) || !weight_matches(beta, GGML_TYPE_Q8_0, beta_channels) ||
            !supports(graph_backend(g), input, qkv, beta) || inkling_backend() == nullptr) return false;

        auto* out = inkling_node(g, kind_id, GGML_TYPE_F32, buffer_floats(), 1, 1, 1, { input, qkv, beta },
            0, use_q5_matvec ? 1 : 0);
        g->inkling_descs.back().cuda_compute = compute;
        results = { ggml_view_2d(g->ctx, out, qkv_channels, 1, qkv_channels * sizeof(float), 0),
            ggml_view_2d(g->ctx, out, beta_channels, 1, beta_channels * sizeof(float), qkv_channels * sizeof(float)) };
        return true;
    }

    bool try_serve_q6_screened_greedy(TsgGraph* g, int kind, const int* s, int ns, int nip, int nfp,
                                     std::vector<ggml_tensor*>& results)
    {
        constexpr int hidden = 2048, vocabulary = 248320, screened_kind = 127;
        if (kind != FUSED_Q6_SCREENED_GREEDY || ns != 2 || nip != 0 || nfp != 0 || g_backend_type != BACKEND_TYPE_CUDA
            || !g->replayable || g->wide_token_products || row_invariant(g) || !g->host_moe.empty() || !g->tp_partials.empty()
            || tsg::multi_device_live() || inkling_backend() == nullptr
            || !tsg_cuda_q6_greedy_screen_supported(graph_backend(g))) return false;
        const char* enabled = std::getenv("TS_GGML_CUDA_Q6_GREEDY_SCREEN");
        if (enabled == nullptr || std::strcmp(enabled, "1") != 0) return false;

        auto* logits = node_at(g, s[0]);
        auto* packed = node_at(g, s[1]);
        if (!f32_contiguous(logits) || logits->op != GGML_OP_MUL_MAT || logits->ne[0] != vocabulary
            || ggml_nelements(logits) != vocabulary || ggml_get_op_params_i32(logits, 1) != GGML_HINT_NONE
            || ggml_prec_get_acc(logits) != GGML_PREC_UNDEFINED || ggml_prec_get_src(logits, 1) != GGML_PREC_UNDEFINED
            || packed == nullptr || packed->type != GGML_TYPE_I8 || !ggml_is_contiguous(packed)
            || ggml_nbytes(packed) != tsg_cuda_q6_greedy_screen_bytes()) return false;
        auto* weight = logits->src[0];
        auto* activation = logits->src[1];
        const auto resident_weight = [&](const ggml_tensor* tensor) {
            const Leaf* leaf = leaf_of(g, tensor);
            return leaf != nullptr && leaf->role == LEAF_WEIGHT && !leaf->host_only;
        };
        if (weight == nullptr || weight->type != GGML_TYPE_Q6_K || !ggml_is_contiguous(weight)
            || weight->ne[0] != hidden || weight->ne[1] != vocabulary || weight->ne[2] != 1 || weight->ne[3] != 1
            || !f32_contiguous(activation) || activation->ne[0] != hidden || ggml_nelements(activation) != hidden
            || !resident_weight(weight) || !resident_weight(packed)
            || !tsg_cuda_q6_greedy_screen_supported(graph_backend(g), weight, activation)) return false;

        auto* out = inkling_node(g, screened_kind, GGML_TYPE_I32, tsg_cuda_q6_greedy_screen_slots(), 1, 1, 1,
            {weight, activation, packed});
        ggml_set_name(out, "tsg_q6_screened_greedy");
        g->inkling_descs.back().cuda_compute = tsg_cuda_q6_greedy_screen_compute;
        results = { ggml_view_2d(g->ctx, out, 1, 1, sizeof(std::int32_t), 0) };
        return true;
    }

    bool try_serve_hc_thin_q6_up(TsgGraph* g, int kind, const int* s, int ns, int nip, int nfp,
                                 std::vector<ggml_tensor*>& results)
    {
        if (kind != FUSED_HC_THIN_Q6_UP || ns != 2 || nip != 0 || nfp != 0 ||
            g_backend_type != BACKEND_TYPE_CUDA || !g->replayable || g->wide_token_products || row_invariant(g) ||
            tsg::multi_device_live() || !g->host_moe.empty() || !g->tp_partials.empty()) return false;
        using namespace tsg_hc_read;
        auto* input = node_at(g, s[0]);
        if (!f32_contiguous(input) || input->ne[0] != rank || input->ne[2] != 1 || input->ne[3] != 1) return false;
        const auto tokens = input->ne[1];
        if (tokens != 1 && tokens != 2 && tokens != 4) return false;
        const char* enabled = std::getenv(tokens == 1 ? "TS_Q4E_CUDA_THIN_Q6_HC_UP" : "TS_Q4E_CUDA_THIN_Q6_HC_UP_BATCHED");
        if (enabled == nullptr || std::strcmp(enabled, "1") != 0) return false;
        auto* weight = node_at(g, s[1]);
        Leaf* leaf = leaf_of(g, weight);
        if (leaf == nullptr || leaf->role != LEAF_WEIGHT || leaf->host_only || weight->type != GGML_TYPE_Q6_K ||
            weight->ne[0] != rank || weight->ne[1] != width || weight->ne[2] != 1 || weight->ne[3] != 1 ||
            !ggml_is_contiguous(weight) || !thin_q6_up_supported(graph_backend(g)) || inkling_backend() == nullptr) return false;
        bool fused_prepare = false;
        if (tokens == 1 && input->op == GGML_OP_UNARY && ggml_get_unary_op(input) == GGML_UNARY_OP_SILU)
        {
            const char* prepare = std::getenv("TS_GGML_CUDA_HC_Q6_FUSED_PREPARE");
            auto* scaled = input->src[0];
            if (prepare != nullptr && std::strcmp(prepare, "1") == 0 && scaled != nullptr && scaled->op == GGML_OP_SCALE)
            {
                float parameters[2];
                std::memcpy(parameters, scaled->op_params, sizeof(parameters));
                auto* unscaled = scaled->src[0];
                if (parameters[0] == 1.0f / groups && parameters[1] == 0.0f && !std::signbit(parameters[1])
                    && f32_contiguous(unscaled) && ggml_are_same_shape(unscaled, input))
                {
                    fused_prepare = true;
                    input = unscaled;
                }
            }
        }
        auto* out = inkling_node(g, thin_q6_up_kind, GGML_TYPE_F32, thin_q6_up_floats(static_cast<int>(tokens)), 1, 1, 1,
            { input, weight }, 0, fused_prepare ? 1 : 0);
        g->inkling_descs.back().cuda_compute = compute;
        results = { ggml_view_2d(g->ctx, out, width, tokens, width * sizeof(float), 0) };
        return true;
    }

    bool try_serve_hc_read(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip,
                           const float* fp, int nfp, std::vector<ggml_tensor*>& results)
    {
        if (kind != FUSED_HC_READ || g_backend_type != BACKEND_TYPE_CUDA || ns != 5 || nip < 4 || nfp < 1)
            return false;
        using namespace tsg_hc_read;
        if (ip[0] != hidden || ip[1] != groups || ip[2] != rank || ip[3] != 1 || !cuda_hc_read_enabled()) return false;
        ggml_tensor* in[5];
        for (int i = 0; i < ns; ++i)
        {
            in[i] = node_at(g, s[i]);
            if (in[i] == nullptr || !ggml_is_contiguous(in[i]) || in[i]->ne[2] != 1 || in[i]->ne[3] != 1)
                return false;
            if (in[i]->type != (i < 2 ? GGML_TYPE_F32 : GGML_TYPE_BF16)) return false;
        }
        const auto rows = in[0]->ne[1];
        if (rows < min_rows || rows > max_rows || in[0]->ne[0] != width || in[1]->ne[0] != width || in[1]->ne[1] != 1
            || in[2]->ne[0] != width || in[2]->ne[1] != rank || in[3]->ne[0] != width || in[3]->ne[1] != groups
            || in[4]->ne[0] != rank || in[4]->ne[1] != width)
            return false;
        if (in[2]->view_offs % 16 != 0 || in[4]->view_offs % 16 != 0
            || !tsg_hc_read::supported(graph_backend(g)) || inkling_backend() == nullptr)
            return false;
        ggml_tensor* prepared = nullptr;
        auto it = g->hc_prepared_streams.find(in[0]);
        if (it != g->hc_prepared_streams.end() && it->second->src[3] == in[1] && it->second->src[4] == in[3])
        {
            ggml_custom_op_params params;
            std::memcpy(&params, it->second->op_params, sizeof(params));
            const auto* desc = static_cast<const tsg_dsv4_fused_desc*>(params.userdata);
            if (desc->f0 == fp[0]) prepared = it->second;
        }
        ggml_tensor* node = inkling_node(g, tsg_hc_read::kind, GGML_TYPE_F32,
            prepared != nullptr ? prepared_read_floats : buffer_floats, 1, 1, 1,
            { in[0], in[1], in[2], in[3], in[4], prepared }, static_cast<int>(rows), 0, 0, 0, fp[0]);
        g->inkling_descs.back().cuda_compute = tsg_hc_read::compute;
        results = { ggml_view_2d(g->ctx, node, hidden, rows, hidden * sizeof(float), 0),
            ggml_view_2d(g->ctx, node, groups, rows, groups * sizeof(float), inject_offset * sizeof(float)) };
        return true;
    }

    void plan_hc_up_gemv(TsgGraph* g, ggml_tensor* mixed, ggml_tensor* norm, ggml_tensor* gates,
                         std::int64_t n, std::int64_t streams)
    {
        using namespace tsg_hc_read;
        if (g_backend_type != BACKEND_TYPE_CUDA || !g->replayable || n != hidden || streams != groups) return;
        static const bool enabled = [] {
            const char* opt = std::getenv("TS_GGML_CUDA_HC_UP_GEMV");
            return opt != nullptr && std::strcmp(opt, "1") == 0;
        }();
        if (!enabled) return;

        const auto vector = [](const ggml_tensor* t, int n) {
            return f32_contiguous(t) && t->ne[0] == n && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
        };
        if (!vector(norm, width) || !vector(gates, width)) return;
        // Row-invariant decode wraps the one-row product in a reshape with the same extents.
        if (gates->op == GGML_OP_RESHAPE) gates = gates->src[0];
        if (!vector(gates, width) || gates->op != GGML_OP_MUL_MAT ||
            ggml_prec_get_acc(gates) != GGML_PREC_UNDEFINED || ggml_prec_get_src(gates, 0) != GGML_PREC_UNDEFINED ||
            ggml_prec_get_src(gates, 1) != GGML_PREC_UNDEFINED)
            return;
        ggml_tensor* weights = gates->src[0];
        ggml_tensor* lo = gates->src[1];
        if (!vector(lo, rank) || lo->view_offs % (2 * sizeof(float)) != 0 ||
            weights->type != GGML_TYPE_BF16 || !ggml_is_contiguous(weights) ||
            weights->ne[0] != rank || weights->ne[1] != width || weights->ne[2] != 1 || weights->ne[3] != 1 ||
            weights->view_offs % (2 * sizeof(ggml_bf16_t)) != 0)
            return;
        g->hc_up_gemvs.push_back({mixed, norm, weights, lo});
    }

    void lower_hc_up_gemvs(TsgGraph* g)
    {
        using namespace tsg_hc_read;
        // Segmented graphs execute on ggml directly. Decide once all segments have been recorded.
        if (g->hc_up_gemvs.empty() || !g->host_moe.empty() || !g->tp_partials.empty() || g->dit_regions > 0 ||
            g->wide_token_products || tsg::multi_device_live() ||
            !tsg_hc_read::supported(graph_backend(g)) || inkling_backend() == nullptr)
            return;
        for (const auto& [mixed, norm, weights, lo] : g->hc_up_gemvs)
        {
            auto* fused = inkling_node(g, up_gemv_kind, GGML_TYPE_F32, hidden, 1, 1, 1, {norm, weights, lo});
            g->inkling_descs.back().cuda_compute = tsg_hc_read::compute;
            // Preserve the existing result's identity for its consumers and replace only the operation.
            mixed->op = fused->op;
            std::memcpy(mixed->op_params, fused->op_params, sizeof(mixed->op_params));
            std::copy_n(fused->src, GGML_MAX_SRC, mixed->src);
        }
        g->hc_up_gemvs.clear();
    }

    // TS_GDN_DECODE_BATCH=0 runs the batched delta-net decode regions as their per-sequence ops (measuring, bisecting).
    bool gdn_decode_batch_enabled()
    {
        static const bool on = []() { const char* e = std::getenv("TS_GDN_DECODE_BATCH"); return e == nullptr || std::strcmp(e, "0") != 0; }();
        return on;
    }

    bool gdn_packed_decode_enabled()
    {
        static const bool on = []() {
            const char* e = std::getenv("TS_GGML_CUDA_GDN_PACKED_DECODE");
            return e != nullptr && std::strcmp(e, "1") == 0;
        }();
        return on;
    }

    bool try_serve_prefill_row_join(TsgGraph* g, int kind, const int* s, int ns, int nip, int nfp,
        std::vector<ggml_tensor*>& results)
    {
        if (kind != FUSED_PREFILL_ROW_JOIN || ns < 2 || ns > TSG_PREFILL_ROW_JOIN_MAX || nip != 0 || nfp != 0
            || g_backend_type != BACKEND_TYPE_CUDA || !g->host_moe.empty() || !g->tp_partials.empty()
            || inkling_backend() == nullptr)
            return false;
        tsg_gdn_batch batch;
        batch.n = ns;
        std::int64_t width = 0, rows = 0;
        for (int i = 0; i < ns; ++i)
        {
            ggml_tensor* t = node_at(g, s[i]);
            if (!f32_contiguous(t) || t->ne[0] < 1 || t->ne[0] > 32768 || t->ne[1] < 1 || t->ne[1] > 16384 - rows
                || t->ne[2] != 1 || t->ne[3] != 1 || (i > 0 && t->ne[0] != width))
                return false;
            width = t->ne[0];
            rows += t->ne[1];
            batch.leaf[i] = t;
        }

        ggml_tensor* args[GGML_MAX_SRC] = {};
        // ggml_custom_4d requires strictly fewer than GGML_MAX_SRC operands.
        const int direct = ns < GGML_MAX_SRC ? ns : GGML_MAX_SRC - 2;
        for (int i = 0; i < direct; ++i) args[i] = batch.leaf[i];
        if (direct < ns)
        {
            // A view has no device work. Its edges make the extra sources run before the custom node.
            auto* ready = ggml_view_1d(g->ctx, batch.leaf[direct], 1, 0);
            for (int i = direct + 1; i < ns; ++i) ready->src[i - direct] = batch.leaf[i];
            args[direct] = ready;
        }

        g->prefill_row_joins.push_back(batch);
        auto& desc = g->inkling_descs.emplace_back();
        desc.kind = TSG_PREFILL_ROW_JOIN;
        desc.cuda_compute = tsg_gdn_cuda_compute;
        desc.object = &g->prefill_row_joins.back();
        auto* out = ggml_custom_4d(g->ctx, GGML_TYPE_F32, width, rows, 1, 1, args, std::min(ns, GGML_MAX_SRC - 1),
            tsg_dsv4_fused_cpu, 1, &desc);
        g->inkling_nodes++;
        if (direct < ns)
        {
            // Keep every extra source's allocation live until the custom node has read it.
            auto* joined = ggml_view_2d(g->ctx, out, width, rows, width * sizeof(float), 0);
            for (int i = direct; i < ns; ++i) joined->src[1 + i - direct] = batch.leaf[i];
            out = joined;
        }
        results = { out };
        return true;
    }

    bool try_serve_gdn_output_norm(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip,
        const float* fp, int nfp, std::vector<ggml_tensor*>& results)
    {
        if (kind != FUSED_GATED_RMS_NORM || ns != 3 || (nip != 1 && nip != 2) || nfp != 1 ||
            g_backend_type != BACKEND_TYPE_CUDA || !g->host_moe.empty() || !g->tp_partials.empty() ||
            ip[0] < 0 || ip[0] > 1 || !std::isfinite(fp[0]) || fp[0] <= 0.0f)
            return false;
        const bool prefill = nip == 2;
        const bool packed_prefill = prefill && ip[1] == 2;
        if (prefill ? ip[1] != 1 && !packed_prefill : !g->replayable) return false;
        const int max_rows = packed_prefill ? 4096 :
            (prefill ? TSG_GDN_PREFILL_MAX_SEQUENCES * TSG_GDN_PREFILL_MAX_TOKENS : TSG_GDN_BATCH_MAX);
        static const bool enabled = [] {
            const char* e = std::getenv("TS_GGML_CUDA_GDN_GATED_NORM");
            return e != nullptr && std::strcmp(e, "1") == 0;
        }();
        if (!enabled || inkling_backend() == nullptr) return false;
        ggml_tensor *scores = node_at(g, s[0]), *gate = node_at(g, s[1]), *weight = node_at(g, s[2]);
        if (!f32_contiguous(scores) || !f32_contiguous(weight) || gate == nullptr || gate->type != GGML_TYPE_F32 ||
            scores->ne[0] != 128 || scores->ne[1] < 1 || scores->ne[1] > 64 ||
            scores->ne[2] < 2 || scores->ne[2] > max_rows || scores->ne[3] != 1 ||
            ggml_nelements(weight) != 128 || !ggml_are_same_shape(scores, gate) || gate->nb[0] != sizeof(float) ||
            (prefill && !packed_prefill && !ggml_is_contiguous(gate)) ||
            (gate->view_offs | gate->nb[1] | gate->nb[2]) % 16 != 0)
            return false;
        auto* out = inkling_node(g, TSG_GDN_DECODE_OUTPUT_NORM, GGML_TYPE_F32, 128, scores->ne[1], scores->ne[2], 1,
            { scores, gate, weight }, static_cast<int>(ip[0]), packed_prefill ? 1 : 0, 0, 0, fp[0]);
        g->inkling_descs.back().cuda_compute = tsg_gdn_cuda_compute;
        results = { out };
        return true;
    }

    bool try_serve_ple_uva(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip,
        std::vector<ggml_tensor*>& results)
    {
        if (kind != FUSED_PLE_UVA_LOOKUP || g_backend_type != BACKEND_TYPE_CUDA || ns != 1 || nip != 1
            || inkling_backend() == nullptr) return false;
        ggml_tensor* ids = node_at(g, s[0]);
        if (ids == nullptr || ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids)
            || ids->ne[0] < 32 || ids->ne[0] > 16 * 1024 || ids->ne[0] % 16 != 0 || ggml_nelements(ids) != ids->ne[0])
            return false;
        auto table = tsg_ple_uva_find(ip[0], graph_backend(g));
        if (table == nullptr) return false;
        g->ple_uva_tables.push_back(std::move(table));
        ggml_tensor* node = inkling_node(g, TSG_PLE_UVA_LOOKUP, GGML_TYPE_F32, 2048, ids->ne[0] / 16, 1, 1, { ids });
        auto& desc = g->inkling_descs.back();
        desc.cuda_compute = tsg_ple_uva_compute;
        desc.object = g->ple_uva_tables.back().get();
        results = { node };
        return true;
    }

    bool try_serve_dflash_selector_top16(TsgGraph* g, int kind, const int* s, int ns, int nip, int nfp,
                                         std::vector<ggml_tensor*>& results)
    {
        if (kind != FUSED_DFLASH_SELECTOR_TOP16 || ns != 1 || nip != 0 || nfp != 0 ||
            g_backend_type != BACKEND_TYPE_CUDA || !g->replayable || g->wide_token_products ||
            tsg::multi_device_live() ||
            !g->host_moe.empty() || !g->tp_partials.empty()) return false;
        const char* enabled = std::getenv("TS_GGML_CUDA_DFLASH_SELECTOR_TOP16");
        if (enabled == nullptr || std::strcmp(enabled, "1") != 0) return false;
        auto* logits = node_at(g, s[0]);
        using namespace tsg_dflash_top16;
        if (!f32_contiguous(logits) || logits->ne[0] != vocabulary || logits->ne[1] < 1 || logits->ne[1] > max_rows ||
            logits->ne[2] != 1 || logits->ne[3] != 1 || inkling_backend() == nullptr) return false;
        const auto rows = logits->ne[1];
        auto* out = inkling_node(g, tsg_dflash_top16::kind, GGML_TYPE_I32, storage_indices_per_row * rows, 1, 1, 1, { logits });
        g->inkling_descs.back().cuda_compute = compute;
        results = { ggml_view_2d(g->ctx, out, picks, rows, picks * sizeof(std::int32_t), 0) };
        return true;
    }

    bool try_serve_q4_expert_down(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip, int nfp,
                                  std::vector<ggml_tensor*>& results)
    {
        if (kind != FUSED_MOE_WEIGHTED_REDUCE || ns != 2 || nip != 1 || (ip[0] != 1 && ip[0] != 2) || nfp != 0 ||
            g_backend_type != BACKEND_TYPE_CUDA || !g->replayable || !g->backend_fusions || g->wide_token_products ||
            row_invariant(g) || tsg::multi_device_live() ||
            !g->host_moe.empty() || !g->tp_partials.empty()) return false;
        const bool verify = ip[0] == 2;
        const char* enabled = std::getenv(verify ? "TS_GGML_CUDA_FUSED_VERIFY_EXPERT_DOWN" : "TS_GGML_CUDA_FUSED_Q4_EXPERT_DOWN");
        if (enabled == nullptr || std::strcmp(enabled, "1") != 0) return false;
        const char* disable_fusion = std::getenv("GGML_CUDA_DISABLE_FUSION");
        if (disable_fusion != nullptr && std::atoi(disable_fusion) != 0) return false;

        using namespace tsg_q4_expert_down;
        auto* down = node_at(g, s[0]);
        auto* weights = node_at(g, s[1]);
        if (down == nullptr || down->op != GGML_OP_MUL_MAT_ID || !f32_contiguous(weights)) return false;
        auto* experts = down->src[0];
        auto* input = down->src[1];
        auto* ids = down->src[2];
        if (experts == nullptr || experts->type != GGML_TYPE_Q4_K || !ggml_is_contiguous(experts) ||
            experts->ne[0] != inner || experts->ne[1] != hidden || experts->ne[2] != expert_count || experts->ne[3] != 1 ||
            !f32_contiguous(input) || input->op != GGML_OP_GLU || ggml_get_glu_op(input) != GGML_GLU_OP_SWIGLU ||
            input->ne[0] != inner || input->ne[1] != routes || input->ne[3] != 1) return false;
        const auto rows = input->ne[2];
        if (rows < (verify ? 2 : 1) || (!verify && rows > 2) || ids == nullptr || ids->type != GGML_TYPE_I32 ||
            ids->ne[0] != routes || ids->ne[1] != rows || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            ids->nb[0] != sizeof(std::int32_t) || ids->nb[1] < routes * sizeof(std::int32_t) || ids->nb[1] % sizeof(std::int32_t) != 0 ||
            weights->ne[0] != 1 || weights->ne[1] != routes || weights->ne[2] != rows || weights->ne[3] != 1) return false;
        Leaf* leaf = leaf_of(g, experts);
        if (leaf == nullptr || leaf->role != LEAF_WEIGHT || leaf->host_only || inkling_backend() == nullptr ||
            !supports(graph_backend(g), experts, input, ids)) return false;

        auto default_product = [](const ggml_tensor* product) {
            return ggml_get_op_params_i32(product, 1) == GGML_HINT_NONE && ggml_prec_get_acc(product) == GGML_PREC_UNDEFINED
                && ggml_prec_get_src(product, 1) == GGML_PREC_UNDEFINED;
        };
        if (verify && !default_product(down)) return false;
        const char* gate_up_enabled = std::getenv("TS_GGML_CUDA_C1_IQ4_GATE_UP");
        if (rows == 1 && gate_up_enabled != nullptr && std::strcmp(gate_up_enabled, "1") == 0
            && ggml_get_op_params_i32(input, 1) == 0 && default_product(down))
        {
            auto matches_projection = [&](ggml_tensor* product) {
                if (!f32_contiguous(product) || product->op != GGML_OP_MUL_MAT_ID || product->src[2] != ids
                    || !ggml_are_same_shape(product, input) || !default_product(product)) return false;
                auto* stack = product->src[0];
                if (stack == nullptr || stack->type != GGML_TYPE_IQ4_XS || !ggml_is_contiguous(stack)
                    || stack->ne[0] != hidden || stack->ne[1] != inner || stack->ne[2] != expert_count || stack->ne[3] != 1)
                    return false;
                const Leaf* weights_leaf = leaf_of(g, stack);
                return weights_leaf != nullptr && weights_leaf->role == LEAF_WEIGHT && !weights_leaf->host_only;
            };
            auto* gate = input->src[0];
            auto* up = input->src[1];
            if (matches_projection(gate) && matches_projection(up) && gate->src[1] == up->src[1])
            {
                auto* activation = gate->src[1];
                if (f32_contiguous(activation) && activation->ne[0] == hidden && ggml_nelements(activation) == hidden)
                {
                    auto* q8 = inkling_node(g, quantize_kind, GGML_TYPE_I8, hidden / q8_values * q8_bytes, 1, 1, 1, { activation });
                    g->inkling_descs.back().cuda_compute = quantize;
                    input = inkling_node(g, c1_gate_up_kind, GGML_TYPE_F32, inner, routes, 1, 1,
                        { gate->src[0], up->src[0], q8, ids });
                    g->inkling_descs.back().cuda_compute = gate_up;
                }
            }
        }

        auto* quantized = inkling_node(g, quantize_kind, GGML_TYPE_I8, scratch_bytes(rows), 1, 1, 1, { input });
        g->inkling_descs.back().cuda_compute = quantize;
        auto* output = inkling_node(g, down_kind, GGML_TYPE_F32, hidden, rows, 1, 1, { experts, quantized, ids, weights });
        g->inkling_descs.back().cuda_compute = compute;
        results = { output };
        return true;
    }

    bool try_serve_ple_conv(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip,
        std::vector<ggml_tensor*>& results)
    {
        const int n = ns - 4;
        if (kind != FUSED_BATCHED_PLE_CONV || n < 2 || n > TSG_GDN_BATCH_MAX || nip != 1 || ip[0] < 1 || ip[0] > 8 ||
            g_backend_type != BACKEND_TYPE_CUDA || !g->replayable || !g->host_moe.empty() || !g->tp_partials.empty() ||
            inkling_backend() == nullptr)
            return false;
        ggml_tensor *normed = node_at(g, s[0]), *gated = node_at(g, s[1]), *stream = node_at(g, s[2]), *weight = node_at(g, s[3]);
        if (!f32_contiguous(normed) || !f32_contiguous(gated) || !f32_contiguous(stream) || !f32_contiguous(weight)) return false;
        const auto width = normed->ne[0], taps = weight->ne[1], history = (taps - 1) * ip[0];
        if (width < 128 || width > 32768 || normed->ne[1] != n || normed->ne[2] != 1 || normed->ne[3] != 1 ||
            !ggml_are_same_shape(normed, gated) || !ggml_are_same_shape(normed, stream) ||
            weight->ne[0] != width || taps < 2 || taps > 8 || weight->ne[2] != 1 || weight->ne[3] != 1)
            return false;
        tsg_gdn_batch b;
        b.n = n;
        for (int i = 0; i < n; i++)
        {
            ggml_tensor* t = node_at(g, s[i + 4]);
            if (!f32_contiguous(t) || t->ne[0] != width || t->ne[1] != history || t->ne[2] != 1 || t->ne[3] != 1 ||
                std::find(b.leaf, b.leaf + i, t) != b.leaf + i)
                return false;
            bool own_state = false;
            for (const Leaf& leaf : g->leaves)
                if (leaf.tensor == t)
                {
                    own_state = leaf.role == LEAF_STATE && leaf.data != nullptr && !leaf.host_only;
                    break;
                }
            if (!own_state) return false;
            b.leaf[i] = t;
        }
        g->gdn_batches.push_back(b);
        auto* out = inkling_node(g, TSG_PLE_DECODE_CONVS, GGML_TYPE_F32, width, n, 1, 1,
            { normed, gated, stream, weight }, static_cast<int>(ip[0]));
        auto& desc = g->inkling_descs.back();
        desc.cuda_compute = tsg_gdn_cuda_compute;
        desc.object = &g->gdn_batches.back();
        results = { out };
        return true;
    }

    bool try_serve_prefill_causal_conv(TsgGraph* g, int kind, const int* s, int ns, int nip, int nfp,
                                       const std::int64_t* ip, const float* fp, std::vector<ggml_tensor*>& results)
    {
        if (kind != FUSED_PREFILL_CAUSAL_CONV_SILU || ns != 3 || nip != nfp || nip > 1 ||
            g_backend_type != BACKEND_TYPE_CUDA || g->replayable ||
            !g->host_moe.empty() || !g->tp_partials.empty() || inkling_backend() == nullptr) return false;
        ggml_tensor* input = node_at(g, s[0]);
        ggml_tensor* history = node_at(g, s[1]);
        ggml_tensor* weight = node_at(g, s[2]);
        if (input == nullptr || input->type != GGML_TYPE_F32 || input->ne[2] != 1 || input->ne[3] != 1 ||
            input->nb[0] != sizeof(float) || input->nb[1] % sizeof(float) != 0 ||
            !f32_contiguous(history) || !f32_contiguous(weight)) return false;
        const auto channels = input->ne[0], rows = input->ne[1], taps = weight->ne[0];
        if (rows <= 16 || rows > 65535 || channels <= 0 || channels > INT_MAX ||
            input->nb[1] < channels * sizeof(float) ||
            (taps != 2 && taps != 3 && taps != 4 && taps != 5 && taps != 7 && taps != 9 && taps != 15) ||
            weight->ne[1] != channels || weight->ne[2] != 1 || weight->ne[3] != 1 ||
            history->ne[0] != taps - 1 || history->ne[1] != channels ||
            history->ne[2] != 1 || history->ne[3] != 1) return false;
        constexpr int head_width = TSG_GDN_PREFILL_STATE_WIDTH;
        const std::int64_t normalized_heads = nip == 1 ? ip[0] : 0;
        if (nip == 1 && (normalized_heads < 1 || normalized_heads >= channels / head_width ||
            channels % head_width != 0 || (taps != 3 && taps != 4) || !std::isfinite(fp[0]) || fp[0] <= 0)) return false;
        auto* out = inkling_node(g, TSG_PREFILL_CAUSAL_CONV_SILU, GGML_TYPE_F32, channels, rows + taps - 1, 1, 1,
            { input, history, weight }, static_cast<int>(normalized_heads), 0, 0, 0, nfp ? fp[0] : 0.0f);
        g->inkling_descs.back().cuda_compute = tsg_prefill_causal_conv_silu_cuda_compute;
        const auto normalized_width = head_width * normalized_heads;
        const auto remainder = channels - normalized_width;
        results = {
            ggml_view_2d(g->ctx, out, remainder, rows, remainder * sizeof(float), normalized_width * rows * sizeof(float)),
            ggml_view_2d(g->ctx, out, taps - 1, channels, (taps - 1) * sizeof(float), channels * rows * sizeof(float)),
        };
        if (normalized_heads > 0)
            results.push_back(ggml_view_3d(g->ctx, out, head_width, normalized_heads, rows, head_width * sizeof(float),
                normalized_width * sizeof(float), 0));
        return true;
    }

    // No-op views on either side of the custom node order and hold descriptor inputs without
    // retaining an entire layer's prepared rows to graph end. Each view can carry nine more sources.
    ggml_tensor* gdn_prefill_operand_views(ggml_context* ctx, ggml_tensor* base, std::int64_t width,
                                           const std::vector<ggml_tensor*>& operands)
    {
        for (std::size_t first = 0; first < operands.size(); first += GGML_MAX_SRC - 1)
        {
            base = ggml_view_1d(ctx, base, width, 0);
            for (std::size_t i = 0; i < GGML_MAX_SRC - 1 && first + i < operands.size(); i++)
                base->src[i + 1] = operands[first + i];
        }
        return base;
    }

    bool try_serve_gdn_prefill_scans(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip,
                                     std::vector<ggml_tensor*>& results)
    {
        if (kind != FUSED_DELTA_NET_PREFILL_SCANS || nip < 3 || g_backend_type != BACKEND_TYPE_CUDA ||
            !g->host_moe.empty() || !g->tp_partials.empty() || inkling_backend() == nullptr) return false;
        const auto n = ip[0];
        if (n < 2 || n > TSG_GDN_PREFILL_MAX_SEQUENCES || ns != 6 * n) return false;
        const bool flat = nip == n + 2 && ip[n + 1] == 1;
        if (!flat && nip != n + 1) return false;
        constexpr int width = TSG_GDN_PREFILL_STATE_WIDTH;
        tsg_gdn_prefill_batch batch{};
        batch.count = static_cast<int>(n);
        int total_rows = 0;
        std::vector<ggml_tensor*> operands;
        operands.reserve(ns);
        for (int i = 0; i < n; i++)
        {
            const auto count = ip[i + 1];
            if (count < 1 || count > TSG_GDN_PREFILL_MAX_TOKENS) return false;
            for (int j = 0; j < 6; j++)
            {
                ggml_tensor* t = node_at(g, s[6 * i + j]);
                if (t == nullptr || t->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(t) || t->ne[3] != 1) return false;
                operands.push_back(t);
            }
            const auto at = 6 * i;
            ggml_tensor *q = operands[at], *k = operands[at + 1], *v = operands[at + 2];
            ggml_tensor *gate = operands[at + 3], *beta = operands[at + 4], *state = operands[at + 5];
            if (!i)
            {
                if (q->ne[1] < 1 || v->ne[1] > 64 || v->ne[1] < q->ne[1] || v->ne[1] % q->ne[1] != 0) return false;
                batch.heads = static_cast<int>(v->ne[1]);
                batch.key_heads = static_cast<int>(q->ne[1]);
            }
            if (q->ne[0] != width || q->ne[1] != batch.key_heads || q->ne[2] != count ||
                !ggml_are_same_shape(q, k) || !ggml_are_same_stride(q, k) ||
                v->ne[0] != width || v->ne[1] != batch.heads || v->ne[2] != count ||
                gate->ne[0] != 1 || gate->ne[1] != batch.heads || gate->ne[2] != count ||
                !ggml_are_same_shape(gate, beta) || !ggml_is_contiguous(gate) || !ggml_is_contiguous(beta) ||
                state->ne[0] != width || state->ne[1] != width || state->ne[2] != batch.heads || !ggml_is_contiguous(state))
                return false;
            auto state_base = [](ggml_tensor* t) { return t->view_src != nullptr ? t->view_src : t; };
            const ggml_tensor* backing = state_base(state);
            const Leaf* leaf = leaf_of(g, backing);
            if (leaf == nullptr || leaf->role != LEAF_STATE || leaf->data == nullptr || leaf->host_only) return false;
            for (int j = 0; j < i; j++)
                if (state_base(batch.sequences[j].state) == backing) return false;
            batch.sequences[i] = { q, k, v, gate, beta, state, total_rows, static_cast<int>(count) };
            total_rows += static_cast<int>(count);
        }

        g->gdn_prefill_batches.push_back(batch);
        const std::int64_t row_width = width * batch.heads;
        ggml_tensor* inputs = gdn_prefill_operand_views(g->ctx, operands.front(), 1, operands);
        ggml_tensor* scan = inkling_node(g, TSG_GDN_PREFILL_SCANS, GGML_TYPE_F32, row_width, total_rows, 1, 1, { inputs });
        auto& desc = g->inkling_descs.back();
        desc.cuda_compute = tsg_gdn_prefill_cuda_compute;
        desc.object = &g->gdn_prefill_batches.back();
        ggml_tensor* held = gdn_prefill_operand_views(g->ctx, scan, row_width * total_rows, operands);
        if (flat)
        {
            results = { ggml_view_2d(g->ctx, held, row_width, total_rows, row_width * sizeof(float), 0) };
            return true;
        }
        for (int i = 0; i < batch.count; i++)
        {
            const auto& sequence = batch.sequences[i];
            results.push_back(ggml_view_2d(g->ctx, held, row_width, sequence.count,
                row_width * sizeof(float), row_width * sequence.first * sizeof(float)));
        }
        return true;
    }

    // A gated delta-net layer's decode step over several sequences as one node per stage on ggml_cuda. The windows and
    // states follow the fixed inputs and are updated in place. The optional packed regions enclose the existing regions,
    // so a backend or shape that declines them still gets the existing convolution and scan kernels when available.
    bool try_serve_gdn_decode(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip,
        const float* fp, int nfp, std::vector<ggml_tensor*>& results)
    {
        const bool activated = kind == FUSED_DELTA_NET_DECODE_ACTIVATED_CONVS;
        const bool packed = kind == FUSED_DELTA_NET_DECODE_PACKED_SCANS;
        if (!activated && !packed && kind != FUSED_DELTA_NET_DECODE_CONVS && kind != FUSED_DELTA_NET_DECODE_SCANS)
            return false;
        if (g_backend_type != BACKEND_TYPE_CUDA || !gdn_decode_batch_enabled() || inkling_backend() == nullptr) return false;
        const int min_sequences = qwen4_cuda_decode_option("TS_Q4E_CUDA_GDN_C1_BATCH", false) && g->replayable
            && !g->wide_token_products && !row_invariant(g) && g->host_moe.empty() && g->tp_partials.empty()
            && !tsg::multi_device_live() ? 1 : 2;
        const bool single = min_sequences == 1 && ns == (activated ? 3 : 6);
        if ((activated || packed) && !single && !gdn_packed_decode_enabled()) return false;
        std::vector<ggml_tensor*> in(static_cast<std::size_t>(ns));
        for (int i = 0; i < ns; i++)
            if ((in[static_cast<std::size_t>(i)] = node_at(g, s[i])) == nullptr) return false;
        auto rows = [](const ggml_tensor* t) { return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float); };
        // The node reads and writes the windows and states through its object, not as sources, so the allocator never
        // places them: each must be a state leaf with bytes of its own (bound to its device copy when the graph is built).
        auto own_state = [g](const ggml_tensor* t) {
            if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return false;
            for (const Leaf& leaf : g->leaves)
                if (leaf.tensor == t)
                    return leaf.role == LEAF_STATE && leaf.data != nullptr && !leaf.host_only && leaf.bytes >= tsg::kLeastStateDeviceCopyBytes;
            return false;
        };
        tsg_gdn_batch b;
        if (activated || kind == FUSED_DELTA_NET_DECODE_CONVS)
        {
            // x [channels, n] (rows at any stride), kernel [taps, channels], then the windows [taps - 1, channels].
            if (ns < 2 + min_sequences || ns - 2 > TSG_GDN_BATCH_MAX) return false;
            ggml_tensor *x = in[0], *kern = in[1];
            const std::int64_t channels = x->ne[0], taps = kern->ne[0], n = ns - 2;
            if (!rows(x) || x->ne[1] != n || x->ne[2] != 1 || x->ne[3] != 1 || !f32_contiguous(kern) || kern->ne[1] != channels
                || taps < 2 || taps > 8)
                return false;
            b.n = static_cast<int>(n);
            for (int q = 0; q < b.n; q++)
            {
                ggml_tensor* w = in[static_cast<std::size_t>(2 + q)];
                if (!own_state(w) || w->ne[0] != taps - 1 || ggml_nelements(w) != (taps - 1) * channels) return false;
                b.leaf[q] = w;
            }
            g->gdn_batches.push_back(b);
            const auto cuda_kind = activated ? TSG_GDN_DECODE_ACTIVATED_CONVS : TSG_GDN_DECODE_CONVS;
            ggml_tensor* node = inkling_node(g, cuda_kind, GGML_TYPE_F32, channels, n, 1, 1, { x, kern });
            g->inkling_descs.back().cuda_compute = tsg_gdn_cuda_compute;
            g->inkling_descs.back().object = &g->gdn_batches.back();
            results = { node };
            return true;
        }
        if (packed)
        {
            if (ns < 5 + min_sequences || ns - 5 > TSG_GDN_BATCH_MAX || nip != 4 || nfp != 1 || !std::isfinite(fp[0]) || fp[0] <= 0.0f)
                return false;
            const std::int64_t dk = ip[0], kHeads = ip[1], dv = ip[2], vHeads = ip[3], n = ns - 5;
            if (!tsg_gdn_scan_supported(dk, dv) || kHeads < 1 || vHeads < kHeads || vHeads > INT32_MAX || vHeads % kHeads != 0)
                return false;
            ggml_tensor *qkv = in[0], *alpha = in[1], *beta = in[2], *dt = in[3], *decay = in[4];
            for (ggml_tensor* t : { qkv, alpha, beta })
                if (!rows(t) || t->ne[1] != n || t->ne[2] != 1 || t->ne[3] != 1) return false;
            if (qkv->ne[0] != 2 * dk * kHeads + dv * vHeads || alpha->ne[0] != vHeads || beta->ne[0] != vHeads
                || !f32_contiguous(dt) || !f32_contiguous(decay) || ggml_nelements(dt) != vHeads || ggml_nelements(decay) != vHeads)
                return false;
            b.n = static_cast<int>(n);
            for (int i = 0; i < b.n; i++)
            {
                ggml_tensor* st = in[static_cast<std::size_t>(5 + i)];
                if (!own_state(st) || ggml_nelements(st) != dk * dv * vHeads) return false;
                b.leaf[i] = st;
            }
            g->gdn_batches.push_back(b);
            ggml_tensor* node = inkling_node(g, TSG_GDN_DECODE_PACKED_SCANS, GGML_TYPE_F32, dv, vHeads, n, 1,
                { qkv, alpha, beta, dt, decay }, static_cast<int>(kHeads), 0, 0, 0, fp[0]);
            g->inkling_descs.back().cuda_compute = tsg_gdn_cuda_compute;
            g->inkling_descs.back().object = &g->gdn_batches.back();
            results = { node };
            return true;
        }
        // q, k [dk, kHeads, 1, n], v [dv, vHeads, 1, n], g, beta [1, vHeads, 1, n], then the states [dk, dv, vHeads].
        if (ns < 5 + min_sequences || ns - 5 > TSG_GDN_BATCH_MAX) return false;
        ggml_tensor *q = in[0], *k = in[1], *v = in[2], *gate = in[3], *beta = in[4];
        const std::int64_t dk = q->ne[0], kHeads = q->ne[1], dv = v->ne[0], vHeads = v->ne[1], n = ns - 5;
        for (ggml_tensor* t : { q, k, v, gate, beta })
            if (!rows(t) || t->ne[2] != 1 || t->ne[3] != n) return false;
        if (!ggml_are_same_shape(q, k) || q->nb[1] != k->nb[1] || q->nb[3] != k->nb[3] || !tsg_gdn_scan_supported(dk, dv)
            || kHeads < 1 || vHeads % kHeads != 0)
            return false;
        if (gate->ne[0] != 1 || gate->ne[1] != vHeads || !ggml_are_same_shape(gate, beta)) return false;
        b.n = static_cast<int>(n);
        for (int i = 0; i < b.n; i++)
        {
            ggml_tensor* st = in[static_cast<std::size_t>(5 + i)];
            if (!own_state(st) || ggml_nelements(st) != dk * dv * vHeads) return false;
            b.leaf[i] = st;
        }
        g->gdn_batches.push_back(b);
        ggml_tensor* node = inkling_node(g, TSG_GDN_DECODE_SCANS, GGML_TYPE_F32, dv, vHeads, n, 1, { q, k, v, gate, beta });
        g->inkling_descs.back().cuda_compute = tsg_gdn_cuda_compute;
        g->inkling_descs.back().object = &g->gdn_batches.back();
        results = { node };
        return true;
    }

    bool try_serve_batched_dense_decode_attention(TsgGraph* g, int kind, const int* s, int ns, const float* fp, int nfp,
        std::vector<ggml_tensor*>& results)
    {
        if (kind != FUSED_BATCHED_DENSE_DECODE_ATTENTION || g_backend_type != BACKEND_TYPE_CUDA || !g->replayable)
            return false;
        static const bool enabled = [] {
            const char* opt = std::getenv("TS_GGML_CUDA_BATCHED_DENSE_DECODE_ATTENTION");
            return opt != nullptr && std::strcmp(opt, "1") == 0;
        }();
        if (!enabled || ns < 7 || (ns - 1) % 3 != 0 || nfp != 1 || !std::isfinite(fp[0]) || inkling_backend() == nullptr)
            return false;
        const int n = (ns - 1) / 3;
        ggml_tensor* q = node_at(g, s[0]);
        if (n > TSG_DECODE_ATTENTION_SEQUENCES || !f32_contiguous(q)
            || q->ne[0] != 256 || q->ne[1] != 16 || q->ne[2] != n || q->ne[3] != 1)
            return false;

        // A window can carry a provisional CONT intended for the per-sequence ggml kernel. Our descriptor instead
        // keeps its independent state leaf, its offset, and its cache head stride. The raw cache is already updated by
        // the graph's SetRows effects. The view itself does not have to be allocated.
        auto bind_cache = [g](ggml_tensor* window, ggml_tensor*& base, std::size_t& offset) {
            if (window == nullptr) return false;
            if (window->op == GGML_OP_CONT && std::strcmp(ggml_get_name(window), "tsg_kv_window_copy") == 0)
                window = window->src[0];
            if (window->op != GGML_OP_VIEW || window->view_src == nullptr) return false;
            ggml_tensor* state = window->view_src;
            const Leaf* leaf = leaf_of(g, state);
            if (leaf == nullptr || leaf->role != LEAF_STATE || leaf->data == nullptr || leaf->host_only
                || state->type != GGML_TYPE_F16 || !ggml_is_contiguous(state)
                || state->ne[0] != 256 || state->ne[2] != 2 || state->ne[3] != 1
                || window->ne[0] != 256 || window->ne[1] <= 0 || window->ne[2] != 2 || window->ne[3] != 1
                || window->nb[0] != state->nb[0] || window->nb[1] != state->nb[1] || window->nb[2] != state->nb[2]
                || window->view_offs % state->nb[1] != 0
                || window->view_offs / state->nb[1] + window->ne[1] > static_cast<std::size_t>(state->ne[1]))
                return false;
            base = state;
            offset = window->view_offs;
            return true;
        };

        tsg_decode_attention_batch batch{};
        batch.sequences = n;
        for (int i = 0; i < n; i++)
        {
            auto& lane = batch.windows[i];
            ggml_tensor* kw = node_at(g, s[1 + 3 * i]);
            ggml_tensor* vw = node_at(g, s[2 + 3 * i]);
            ggml_tensor* mask = node_at(g, s[3 + 3 * i]);
            if (!bind_cache(kw, lane.k, lane.k_offset) || !bind_cache(vw, lane.v, lane.v_offset)
                || kw->ne[1] != vw->ne[1] || kw->ne[1] > TSG_DECODE_ATTENTION_KEYS
                || mask == nullptr || mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(mask)
                || mask->ne[0] != kw->ne[1] || mask->ne[1] != 1 || mask->ne[2] != 1 || mask->ne[3] != 1)
                return false;
            const Leaf* input = leaf_of(g, mask);
            if (input == nullptr || input->role != LEAF_INPUT || input->host_only) return false;
            lane.mask = mask;
        }
        // The pointer table has more operands than one ggml custom node can declare. Its entries are only leaves.
        // Include them in the graph and keep their allocations until the end of the run, including replayed input masks.
        for (int i = 0; i < n; i++)
        {
            const auto& lane = batch.windows[i];
            for (ggml_tensor* leaf : { lane.k, lane.v, lane.mask })
                keep_indirect_graph_leaf(g, leaf);
        }
        g->decode_attention_batches.push_back(batch);
        ggml_tensor* node = inkling_node(g, TSG_DENSE_DECODE_ATTENTION, GGML_TYPE_F32, 256 * 16, n, 1, 1,
            { q }, 0, 0, 0, 0, fp[0]);
        g->inkling_descs.back().cuda_compute = tsg_decode_attention_cuda_compute;
        g->inkling_descs.back().object = &g->decode_attention_batches.back();
        results = { node };
        return true;
    }

    bool try_serve_batched_qsa_keys(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip,
        const float* fp, int nfp, std::vector<ggml_tensor*>& results)
    {
        if (kind != FUSED_BATCHED_QSA_KEYS || g_backend_type != BACKEND_TYPE_CUDA || !g->replayable)
            return false;
        static const bool enabled = [] {
            const char* value = std::getenv("TS_GGML_CUDA_BATCHED_QSA_KEYS");
            return value != nullptr && std::strcmp(value, "1") == 0;
        }();
        if (!enabled || ns < 8 || (ns - 2) % 3 != 0 || nip != 1 || nfp != 4 || ip[0] < 2 || ip[0] > 128 || ip[0] % 2 != 0
            || !std::isfinite(fp[0]) || fp[0] <= 0.0f || !std::isfinite(fp[1]) || fp[1] <= 0.0f
            || !std::isfinite(fp[2]) || !std::isfinite(fp[3]) || inkling_backend() == nullptr)
            return false;
        const int n = (ns - 2) / 3;
        ggml_tensor* raw = node_at(g, s[0]);
        ggml_tensor* norm = node_at(g, s[1]);
        if (n > TSG_QSA_KEY_SEQUENCES || !f32_contiguous(raw) || !f32_contiguous(norm)
            || raw->ne[0] != 128 || raw->ne[1] != n || raw->ne[2] != 1 || raw->ne[3] != 1 || ggml_nelements(norm) != 128)
            return false;
        auto scalar_input = [g](ggml_tensor* t, ggml_type type) {
            if (t == nullptr || t->type != type || ggml_nelements(t) != 1) return false;
            const Leaf* leaf = leaf_of(g, t);
            return leaf != nullptr && leaf->role == LEAF_INPUT && !leaf->host_only;
        };
        tsg_qsa_key_batch batch{};
        batch.sequences = n;
        batch.rotary_dims = static_cast<int>(ip[0]);
        batch.epsilon = fp[0];
        batch.theta_scale = std::pow(fp[1], -2.0f / static_cast<float>(ip[0]));
        batch.frequency_scale = fp[2];
        batch.attention_factor = fp[3];
        for (int i = 0; i < n; i++)
        {
            auto& slot = batch.slots[i];
            slot.cache = node_at(g, s[2 + 3 * i]);
            slot.write_row = node_at(g, s[3 + 3 * i]);
            slot.rotary_position = node_at(g, s[4 + 3 * i]);
            if (slot.cache == nullptr || slot.cache->type != GGML_TYPE_F16 || !ggml_is_contiguous(slot.cache)
                || slot.cache->ne[0] != 256 || slot.cache->ne[1] < 4 || slot.cache->ne[2] != 1 || slot.cache->ne[3] != 1
                || !scalar_input(slot.write_row, GGML_TYPE_I64) || !scalar_input(slot.rotary_position, GGML_TYPE_I32))
                return false;
            const Leaf* cache = leaf_of(g, slot.cache);
            if (cache == nullptr || cache->role != LEAF_STATE || cache->data == nullptr || cache->host_only)
                return false;
        }
        for (int i = 0; i < n; i++)
            for (ggml_tensor* leaf : { batch.slots[i].cache, batch.slots[i].write_row, batch.slots[i].rotary_position })
                keep_indirect_graph_leaf(g, leaf);
        g->qsa_key_batches.push_back(batch);
        ggml_tensor* node = inkling_node(g, TSG_BATCHED_QSA_KEYS, GGML_TYPE_F32, 1, 1, 1, 1, { raw, norm });
        auto& desc = g->inkling_descs.back();
        desc.cuda_compute = tsg_qsa_keys_cuda_compute;
        desc.object = &g->qsa_key_batches.back();
        results = { node };
        return true;
    }

    bool try_serve_batched_decode_kv_stores(TsgGraph* g, int kind, const int* s, int ns, std::vector<ggml_tensor*>& results)
    {
        if (kind != FUSED_BATCHED_DECODE_KV_STORES || g_backend_type != BACKEND_TYPE_CUDA || !g->replayable)
            return false;
        static const bool enabled = [] {
            const char* opt = std::getenv("TS_GGML_CUDA_BATCHED_DECODE_KV_STORES");
            return opt != nullptr && std::strcmp(opt, "1") == 0;
        }();
        if (!enabled || ns < 8 || (ns - 2) % 3 != 0 || inkling_backend() == nullptr) return false;
        const int n = (ns - 2) / 3;
        ggml_tensor* key = node_at(g, s[0]);
        ggml_tensor* value = node_at(g, s[1]);
        if (n > TSG_KV_STORE_SEQUENCES || !f32_contiguous(key) || !f32_contiguous(value) || !ggml_are_same_shape(key, value)
            || key->ne[0] != 256 || key->ne[1] != 2 || key->ne[2] != n || key->ne[3] != 1)
            return false;
        auto cache_leaf = [g](ggml_tensor* t) {
            if (t == nullptr || t->type != GGML_TYPE_F16 || !ggml_is_contiguous(t)
                || t->ne[0] != 256 || t->ne[1] <= 0 || t->ne[2] != 2 || t->ne[3] != 1)
                return false;
            const Leaf* leaf = leaf_of(g, t);
            return leaf != nullptr && leaf->role == LEAF_STATE && leaf->data != nullptr && !leaf->host_only;
        };
        tsg_kv_store_batch batch{};
        batch.sequences = n;
        for (int i = 0; i < n; i++)
        {
            auto& slot = batch.slots[i];
            slot.key_cache = node_at(g, s[2 + 3 * i]);
            slot.value_cache = node_at(g, s[3 + 3 * i]);
            slot.write_row = node_at(g, s[4 + 3 * i]);
            if (!cache_leaf(slot.key_cache) || !cache_leaf(slot.value_cache) || !ggml_are_same_shape(slot.key_cache, slot.value_cache)
                || slot.write_row == nullptr || slot.write_row->type != GGML_TYPE_I64 || ggml_nelements(slot.write_row) != 1)
                return false;
            const Leaf* row = leaf_of(g, slot.write_row);
            if (row == nullptr || row->role != LEAF_INPUT || row->host_only) return false;
        }
        for (int i = 0; i < n; i++)
            for (ggml_tensor* leaf : { batch.slots[i].key_cache, batch.slots[i].value_cache, batch.slots[i].write_row })
                keep_indirect_graph_leaf(g, leaf);
        g->kv_store_batches.push_back(batch);
        ggml_tensor* node = inkling_node(g, TSG_BATCHED_DECODE_KV_STORES, GGML_TYPE_F32, 1, 1, 1, 1, { key, value });
        auto& desc = g->inkling_descs.back();
        desc.cuda_compute = tsg_kv_store_cuda_compute;
        desc.object = &g->kv_store_batches.back();
        results = { node };
        return true;
    }

    // Inkling 2's attention region (GraphFusion.InklingAttention) as one fused node on ggml_cuda (tsg_inkling_fused.h);
    // false where it cannot be served (the caller then fails the build: the region's ops are a placeholder).
    bool try_serve_inkling(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip, const float* fp, int nfp,
                           std::vector<ggml_tensor*>& results, std::string& why)
    {
        if (kind != FUSED_INKLING_ATTENTION) return false;
        if (g_backend_type != BACKEND_TYPE_CUDA) { why = "not a single-device ggml_cuda graph"; return false; }
        if (inkling_backend() == nullptr) { why = "no fused-op backend"; return false; }
        if (ns != 6 || nip < 6 || nfp < 1)
        {
            why = "inputs q, k, v, T, positions, sink; ip ring, extent, band, first key, floor, row offset; fp scale";
            return false;
        }
        ggml_tensor* in[6];
        for (int i = 0; i < 6; i++)
            if ((in[i] = node_at(g, s[i])) == nullptr) { why = "a missing input"; return false; }
        ggml_tensor *q = in[0], *k = in[1], *v = in[2], *table = in[3], *pos = in[4], *sink = in[5];
        const std::int64_t d = q->ne[0], count = q->ne[1], heads = q->ne[2], keys = k->ne[1], kvh = k->ne[2], dv = v->ne[0];
        if (q->type != GGML_TYPE_F32 || q->nb[0] != sizeof(float) || q->ne[3] != 1) { why = "q is not F32 rows"; return false; }
        if ((k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_F32) || v->type != k->type || k->nb[0] != ggml_type_size(k->type)
            || v->nb[0] != ggml_type_size(v->type) || k->ne[3] != 1 || v->ne[3] != 1)
        {
            why = "K/V are not F16 or F32 rows";
            return false;
        }
        if (k->ne[0] != d || v->ne[1] != keys || v->ne[2] != kvh
            || !tsg_inkling_attention_supported((int)d, (int)dv, (int)heads, (int)kvh))
        {
            why = "a shape the kernels do not take";
            return false;
        }
        // An F16 table (GraphFusion.InklingRelTable) only for prompt rows: the kernels of more than 16 rows read either.
        if ((table->type != GGML_TYPE_F32 && !(table->type == GGML_TYPE_F16 && count > 16)) || !ggml_is_contiguous(table)
            || table->ne[0] != ip[1] + 1 || table->ne[1] != heads || table->ne[2] != count)
        {
            why = "the bias table is not contiguous F32 (or, past 16 rows, F16) [extent + 1, heads, rows]";
            return false;
        }
        if (sink->type != GGML_TYPE_F32 || sink->nb[0] != sizeof(float) || sink->ne[0] != heads || sink->ne[1] != count
            || sink->nb[1] != (size_t)heads * sizeof(float))
        {
            why = "the sink logits are not F32 [heads, rows]";
            return false;
        }
        if (pos->type != GGML_TYPE_I32 || !ggml_is_contiguous(pos) || ip[5] < 0 || ip[5] + count > ggml_nelements(pos))
        {
            why = "the positions do not cover the rows";
            return false;
        }
        for (int i = 0; i < 6; i++)
            if (ip[i] < 0 || ip[i] > INT32_MAX) { why = "an ip out of range"; return false; }
        if (ip[1] < 1) { why = "no extent"; return false; }
        g->inkling_descs.emplace_back();
        tsg_dsv4_fused_desc& desc = g->inkling_descs.back();
        desc.kind = TSG_INKLING_ATTENTION;
        desc.i0 = (int32_t)ip[0]; desc.i1 = (int32_t)ip[1]; desc.i2 = (int32_t)ip[2]; desc.i3 = (int32_t)ip[3];
        desc.i4 = (int32_t)ip[4]; desc.i5 = (int32_t)ip[5];
        desc.f0 = fp[0];
        desc.cuda_compute = tsg_inkling_cuda_compute;
        // The split kernel's partials live past the result, in the node's own tail.
        const std::int64_t workspace = tsg_inkling_attention_workspace_floats(count, heads, kvh, keys, dv);
        const std::int64_t extra = (workspace + dv * heads - 1) / (dv * heads);
        ggml_tensor* args[6] = { q, k, v, table, pos, sink };
        ggml_tensor* node = ggml_custom_4d(g->ctx, GGML_TYPE_F32, dv, heads, count + extra, 1, args, 6, tsg_dsv4_fused_cpu, 1, &desc);
        g->inkling_nodes++;
        results = { extra > 0 ? ggml_view_3d(g->ctx, node, dv, heads, count, node->nb[1], node->nb[2], 0) : node };
        return true;
    }
#endif

    bool try_serve_in_graph(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip, const float* fp, int nfp,
                            std::vector<ggml_tensor*>& results)
    {
        if (g_backend_type != BACKEND_TYPE_CUDA || !takes_dit_nodes(g) || !tsg::h3_fused_enabled()) return false;
        // The ViT decoder's kinds are MiniMax-H3's alone, so they need no program attribute to keep other programs as they
        // were; the DiT's need WideTokenProducts.
        const bool vit = kind == FUSED_VIT_ATTENTION || kind == FUSED_SCALED_RESIDUAL;
        if (!vit && !g->wide_token_products) return false;
        if (!vit && kind != FUSED_SWIGLU_FFN && kind != FUSED_ADALN_MODULATE && kind != FUSED_GATED_RESIDUAL
            && kind != FUSED_TABLE_ROPE_QK_NORM && kind != FUSED_LORA_LINEAR)
            return false;
        std::vector<ggml_tensor*> in(static_cast<std::size_t>(ns));
        for (int i = 0; i < ns; i++) in[static_cast<std::size_t>(i)] = node_at(g, s[i]);
        ggml_context* ctx = g->ctx;
        tsg::H3FusedParams p{};
        switch (kind)
        {
        case FUSED_ADALN_MODULATE:
        {
            // x, the norm weight, mods, the segment table; ip shift, scale; fp eps.
            if (ns != 4 || nip < 2 || nfp < 1) return false;
            ggml_tensor *x = in[0], *w = in[1], *mods = in[2];
            const std::int64_t hidden = x->ne[0], rows = x->ne[1];
            if (!dit_rows(x) || !dit_rows(mods) || mods->ne[0] != hidden || !dit_vector(w, hidden) || ip[0] < 0 || ip[1] < 0) return false;
            HostSegments* segs = host_segment_table(g, in[3], rows, mods->ne[1], std::max(ip[0], ip[1]), tsg_h3_fused_max_segments());
            if (segs == nullptr)
            {
                g->modulations_unserved = true;
                return false;
            }
            p.kind = tsg::H3_FUSED_MODULATE;
            p.a = static_cast<std::int32_t>(ip[0]);
            p.b = static_cast<std::int32_t>(ip[1]);
            p.f0 = fp[0];
            p.segments = segs->segs.data();
            p.nseg = static_cast<std::int32_t>(segs->segs.size() / 4);
            results = { tsg::h3_fused_node(ctx, hidden, rows, { x, w, mods }, p) };
            return true;
        }
        case FUSED_GATED_RESIDUAL:
        {
            // base, mm, [bias], [delta], mods, the segment table; ip gate, bias, delta.
            const bool hasBias = nip > 1 && ip[1] != 0, hasDelta = nip > 2 && ip[2] != 0;
            if (nip < 1 || ns != 4 + (hasBias ? 1 : 0) + (hasDelta ? 1 : 0) || ip[0] < 0) return false;
            int at = 0;
            ggml_tensor* base = in[static_cast<std::size_t>(at++)];
            ggml_tensor* mm = in[static_cast<std::size_t>(at++)];
            ggml_tensor* bias = hasBias ? in[static_cast<std::size_t>(at++)] : nullptr;
            ggml_tensor* delta = hasDelta ? in[static_cast<std::size_t>(at++)] : nullptr;
            ggml_tensor* mods = in[static_cast<std::size_t>(at++)];
            ggml_tensor* table = in[static_cast<std::size_t>(at++)];
            const std::int64_t hidden = base->ne[0], rows = base->ne[1];
            if (!dit_rows(base) || !dit_rows(mm) || mm->ne[0] != hidden || mm->ne[1] != rows || !dit_rows(mods) || mods->ne[0] != hidden)
                return false;
            if ((bias != nullptr && !dit_vector(bias, hidden))
                || (delta != nullptr && (!dit_rows(delta) || delta->ne[0] != hidden || delta->ne[1] != rows)))
                return false;
            HostSegments* segs = host_segment_table(g, table, rows, mods->ne[1], ip[0], tsg_h3_fused_max_segments());
            if (segs == nullptr)
            {
                g->modulations_unserved = true;
                return false;
            }
            p.kind = tsg::H3_FUSED_RESIDUAL;
            p.a = static_cast<std::int32_t>(ip[0]);
            p.segments = segs->segs.data();
            p.nseg = static_cast<std::int32_t>(segs->segs.size() / 4);
            results = { tsg::h3_fused_node(ctx, hidden, rows, { base, mm, bias, delta, mods }, p) };
            return true;
        }
        case FUSED_TABLE_ROPE_QK_NORM:
        {
#if defined(TSG_HAVE_CUDNN)
            // q, k, [q norm], [k norm], cos, signed sin, v; ip rot, norms, attend; fp eps, scale, V scale. The form with its
            // attention only: tsg_cudnn_h3_attention narrows the rotated q and k straight to F16 for cuDNN.
            if (nip < 3 || ip[2] != 1 || nfp < 3) return false;
            const bool qw = (ip[1] & 1) != 0, kw = (ip[1] & 2) != 0;
            if (ns != 5 + (qw ? 1 : 0) + (kw ? 1 : 0)) return false;
            int at = 0;
            ggml_tensor* q = in[static_cast<std::size_t>(at++)];
            ggml_tensor* k = in[static_cast<std::size_t>(at++)];
            ggml_tensor* qn = qw ? in[static_cast<std::size_t>(at++)] : nullptr;
            ggml_tensor* kn = kw ? in[static_cast<std::size_t>(at++)] : nullptr;
            ggml_tensor* cosT = in[static_cast<std::size_t>(at++)];
            ggml_tensor* sinT = in[static_cast<std::size_t>(at++)];
            ggml_tensor* v = in[static_cast<std::size_t>(at++)];
            const std::int64_t D = q->ne[0], H = q->ne[1], S = q->ne[2], rot = ip[0];
            for (const ggml_tensor* t : { q, k, v })
                if (t->type != GGML_TYPE_F32 || t->ne[0] != D || t->ne[1] != H || t->ne[2] != S || t->ne[3] != 1
                    || t->nb[0] != sizeof(float) || t->nb[1] % sizeof(float) != 0 || t->nb[2] % sizeof(float) != 0)
                    return false;
            if ((D != 64 && D != 128) || rot <= 0 || rot % 2 != 0 || rot > D || S > INT32_MAX || !(fp[2] > 0.0f)) return false;
            for (const ggml_tensor* t : { cosT, sinT })
                if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[0] != rot || t->ne[1] != S || t->ne[2] != 1 || t->ne[3] != 1)
                    return false;
            if ((qn != nullptr && !dit_vector(qn, D)) || (kn != nullptr && !dit_vector(kn, D))) return false;
            if (!tsg::h3_cudnn_attention_enabled() || !tsg_cudnn_sdpa_prepare(H, S, D)) return false;
            p.kind = tsg::H3_FUSED_ATTENTION;
            p.a = static_cast<std::int32_t>(rot);
            p.f0 = fp[0];
            p.f1 = fp[2];
            p.f2 = fp[1];
            results = { tsg::h3_fused_node(ctx, D * H, S, { q, k, v, qn, kn, cosT, sinT }, p) };
            return true;
#else
            return false;
#endif
        }
        case FUSED_LORA_LINEAR:
        {
            // x, the weight, then (down, up) per part; ip the slots with a part, the slot rows (0: the weight's). The parts
            // run unmerged in the weight's cuBLAS BF16 GEMM or, with --diffusion-products int8, in its int8 kernel
            // (H3_FUSED_LORA_KCAT: Q4_K, Q6_K or BF16; tsg_cuda_lora_gemm_bf16); otherwise the region's ops run (also unmerged). S1's merged node (H3_FUSED_LORA_GEMM: the update added to the dequantized weight
            // before its BF16 or int8 rounding, which a distillation delta does not survive) is not used for a region.
            if (ns < 2 || (ns - 2) % 2 != 0 || nip < 2) return false;
            ggml_tensor *x = in[0], *w = in[1];
            const int parts = (ns - 2) / 2;
            const std::int64_t mask = ip[0], slotRows = ip[1] > 0 ? ip[1] : w->ne[1];
            int slots = 0;
            for (int b = 0; b < 3; b++) slots += (mask >> b) & 1;
            if (parts > 3 || mask < 0 || mask >= 8 || slots != parts) return false;
            // The rotated INT8 form (int8rot_product): the base product from the weight's rotated rows, with the update unmerged
            // in the same kernel (tsg::cuda_int8_rot_gemm_lora) where its ranks and slots are whole tiles; otherwise the
            // region's ops run, the base product on the form and the update beside it.
            if (Int8RotOperands rot; parts > 0 && int8rot_operands(g, w, x, rot))
            {
                const ggml_type ft = in[2]->type;
                std::int64_t ranks[3] = { 0, 0, 0 };
                bool whole = ft == GGML_TYPE_F16 || ft == GGML_TYPE_F32;
                for (int i = 0; i < parts && whole; i++)
                {
                    const ggml_tensor *down = in[static_cast<std::size_t>(2 + 2 * i)], *up = in[static_cast<std::size_t>(3 + 2 * i)];
                    whole = down->type == ft && up->type == ft && ggml_is_contiguous(down) && ggml_is_contiguous(up)
                        && down->ne[0] == w->ne[0] && up->ne[0] == down->ne[1] && up->ne[1] == slotRows;
                    ranks[i] = down->ne[1];
                }
                if (!whole || !tsg::cuda_int8_rot_lora_takes(w->ne[1], slotRows, static_cast<int>(mask), ranks, parts)) return false;
                const tsg::Int8Rot* weight = int8rot_rows(g, w, rot);
                if (weight == nullptr) return false;
                std::vector<ggml_tensor*> lora{ rot.tokens };
                for (int i = 2; i < ns; i++) lora.push_back(in[static_cast<std::size_t>(i)]);
                results = { tsg::h3_int8rot_lora_node(ctx, int8rot_tokens(g, rot.tokens, rot.swiglu, weight->group), weight, x->ne[1],
                                                       lora, static_cast<int>(mask), slotRows, rot.swiglu) };
                g->widest_product_rows = std::max(g->widest_product_rows, x->ne[1]);
                return true;
            }
            if (parts == 0 || !tsg::h3_lora_kcat_takes(w, x) || !ggml_is_contiguous(w) || x->nb[0] != sizeof(float) ||
                w->ne[2] != 1 || w->ne[3] != 1)
                return false;
            const ggml_type type = parts > 0 ? in[2]->type : GGML_TYPE_COUNT;
            if (type != GGML_TYPE_F16 && type != GGML_TYPE_F32) return false;
            int slot = 0;
            for (int i = 0; i < parts; i++)
            {
                while (slot < 3 && (mask & (1LL << slot)) == 0) slot++;
                ggml_tensor *down = in[static_cast<std::size_t>(2 + 2 * i)], *up = in[static_cast<std::size_t>(3 + 2 * i)];
                if (down->type != type || up->type != type || !ggml_is_contiguous(down) || !ggml_is_contiguous(up)
                    || down->ne[0] != w->ne[0] || up->ne[0] != down->ne[1] || up->ne[1] != slotRows
                    || static_cast<std::int64_t>(slot + 1) * slotRows > w->ne[1])
                    return false;
                slot++;
            }
            // fc2 over fc1's fused SwiGLU reads fc1's [gate | value] and applies the SwiGLU as it narrows (as the H3 graph's
            // loraGemm does): the GLU node and its F32 result leave the graph.
            ggml_tensor* xin = x;
            bool swiglu = false;
            if (x->op == GGML_OP_GLU && ggml_get_glu_op(x) == GGML_GLU_OP_SWIGLU && x->src[1] == nullptr)
            {
                std::int32_t swapped = 0;
                std::memcpy(&swapped, reinterpret_cast<const char*>(x->op_params) + sizeof(std::int32_t), sizeof(swapped));
                const ggml_tensor* gv = x->src[0];
                if (swapped == 0 && gv != nullptr && gv->type == GGML_TYPE_F32 && gv->nb[0] == sizeof(float)
                    && gv->ne[0] == 2 * x->ne[0] && gv->ne[1] == x->ne[1] && gv->ne[2] == 1 && gv->ne[3] == 1)
                {
                    xin = x->src[0];
                    swiglu = true;
                }
            }
            std::vector<ggml_tensor*> srcs{ w, xin };
            for (int i = 2; i < ns; i++) srcs.push_back(in[static_cast<std::size_t>(i)]);
            p.kind = tsg::H3_FUSED_LORA_KCAT;
            p.a = static_cast<std::int32_t>(mask);
            p.b = static_cast<std::int32_t>(slotRows);
            p.f0 = swiglu ? 1.0f : 0.0f;
            results = { tsg::h3_fused_node(ctx, w->ne[1], x->ne[1], srcs, p) };
            return true;
        }
        case FUSED_SWIGLU_FFN:
        {
            // x, gate_up, down[, gate_up's bias, down's bias]; ip split (not served), biased.
            if (nip > 0 && ip[0] == 1) return false;
            const bool biased = nip > 1 && ip[1] != 0;
            if (ns != (biased ? 5 : 3)) return false;
            ggml_tensor *x = in[0], *gu = in[1], *down = in[2];
            ggml_tensor* b1 = biased ? in[3] : nullptr;
            ggml_tensor* b2 = biased ? in[4] : nullptr;
            if (!dit_rows(x) || gu->ne[0] != x->ne[0] || gu->ne[1] != 2 * down->ne[0] || !ggml_is_contiguous(gu)
                || !ggml_is_contiguous(down) || gu->ne[2] != 1 || down->ne[2] != 1)
                return false;
            if (biased && (!dit_vector(b1, gu->ne[1]) || !dit_vector(b2, down->ne[1]))) return false;
            ggml_tensor* mm = nullptr;
            tsg::H3FusedParams narrow{};
            narrow.kind = tsg::H3_FUSED_F16_GEMM;
            narrow.f0 = 1.0f;   // fc2 reads SwiGLU(fc1's [gate | value]) as it narrows its input
            // With --diffusion-products int8 on ggml_cuda, Q4_K and Q6_K weights (a Q4_K_M DiT mixes them): fc1 on the int8
            // route, then fc2 rounding SwiGLU(fc1's [gate | value]) to int8 as it reads it, so the GLU node and its F32
            // [hidden, rows] result leave the graph. Neither product needs the q8_1 guard (each token is rounded against
            // its own peak).
            auto blocked = [](const ggml_tensor* t) {
                return (t->type == GGML_TYPE_Q4_K || t->type == GGML_TYPE_Q6_K) && t->ne[0] % 256 == 0;
            };
            // The rotated INT8 form (tsg_int8_rot.h): fc1 from the tokens' codes, fc2 from the codes of SwiGLU(fc1's
            // [gate | value]), which the tokens' pass computes as it rounds (the GLU node leaves the graph).
            if (ggml_tensor* gv = int8rot_product(g, gu, x))
            {
                if (b1 != nullptr) gv = ggml_add(ctx, gv, b1);
                ggml_tensor* activated = ggml_swiglu(ctx, gv);
                mm = int8rot_product(g, down, activated);
                if (mm == nullptr) mm = tsg_mul_mat(ctx, down, activated);
                if (b2 != nullptr) mm = ggml_add(ctx, mm, b2);
                results = { mm };
                return true;
            }
            if (blocked(gu) && blocked(down))
            {
                if (!tsg::h3_int8_swiglu_ffn_takes(gu, down, x)) return false;
                ggml_tensor* gv = tsg_mul_mat(ctx, gu, x);
                if (b1 != nullptr) gv = ggml_add(ctx, gv, b1);
                mm = tsg::h3_fused_node(ctx, down->ne[1], gv->ne[1], { down, gv, nullptr }, narrow);
                if (b2 != nullptr) mm = ggml_add(ctx, mm, b2);
                results = { mm };
                return true;
            }
            if (gu->type != down->type) return false;
            if (gu->type == GGML_TYPE_BF16)
            {
                // A BF16 DiT's fc1 on the wide route, then fc2 on tsg_cuda_bf16_gemm (cuBLAS BF16 or int8). Not where the
                // graph's modulations run their ops: the native DiT fuses the block's SwiGLU only with its modulations.
                if (g->modulations_unserved || !tsg::h3_cublas_matmul_enabled() || tsg::h3_f32_products_enabled()
                    || x->ne[1] < tsg::h3_cublas_min_rows())
                    return false;
                ggml_tensor* gv = tsg_mul_mat(ctx, gu, x);
                if (b1 != nullptr) gv = ggml_add(ctx, gv, b1);
                mm = tsg::h3_fused_node(ctx, down->ne[1], gv->ne[1], { down, gv, nullptr }, narrow);
            }
            else if (gu->type == GGML_TYPE_F16)
            {
                // F16 weights (the video VAE's) on cuBLAS F16: fc1 without its bias, which fc2's narrowing adds.
                tsg::H3FusedParams plain{};
                plain.kind = tsg::H3_FUSED_F16_GEMM;
                ggml_tensor* gv = tsg::h3_fused_node(ctx, gu->ne[1], x->ne[1], { gu, x, nullptr }, plain);
                mm = tsg::h3_fused_node(ctx, down->ne[1], gv->ne[1], { down, gv, b1 }, narrow);
            }
            else
                return false;
            if (b2 != nullptr) mm = ggml_add(ctx, mm, b2);
            results = { mm };
            return true;
        }
        case FUSED_VIT_ATTENTION:
        {
#if defined(TSG_HAVE_CUDNN)
            // x, w, [bias], cos, signed sin; ip heads, rot, sequences, bias; fp eps, scale, V scale. h3_vit_decode's fused
            // attention: the interleaved qkv product on cuBLAS F16 without its bias, then one cuDNN attention node over the
            // whole batch where an engine takes the batched layout (else one a sequence, concatenated), the bias added in
            // its prep (k and v d and 2d after q, heads 3d apart).
            if (nip < 4 || nfp < 3) return false;
            const bool hasBias = ip[3] != 0;
            if (ns != 4 + (hasBias ? 1 : 0)) return false;
            int at = 0;
            ggml_tensor* x = in[static_cast<std::size_t>(at++)];
            ggml_tensor* w = in[static_cast<std::size_t>(at++)];
            ggml_tensor* bias = hasBias ? in[static_cast<std::size_t>(at++)] : nullptr;
            ggml_tensor* cosT = in[static_cast<std::size_t>(at++)];
            ggml_tensor* sinT = in[static_cast<std::size_t>(at++)];
            const std::int64_t heads = ip[0], rot = ip[1], sequences = ip[2];
            const std::int64_t dim = x->ne[0], rows = x->ne[1];
            if (heads <= 0 || dim % heads != 0 || sequences <= 0 || rows % sequences != 0) return false;
            const std::int64_t D = dim / heads, S = rows / sequences;
            if (!dit_rows(x) || w->type != GGML_TYPE_F16 || !ggml_is_contiguous(w) || w->ne[0] != dim || w->ne[1] != 3 * dim
                || w->ne[2] != 1 || w->ne[3] != 1)
                return false;
            if (bias != nullptr && !dit_vector(bias, 3 * dim)) return false;
            if ((D != 64 && D != 128) || rot <= 0 || rot % 2 != 0 || rot > D || S > INT32_MAX || !(fp[1] > 0.0f)) return false;
            for (const ggml_tensor* t : { cosT, sinT })
                if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[0] != rot || t->ne[1] != S || t->ne[2] != 1 || t->ne[3] != 1)
                    return false;
            if (fp[2] != tsg::h3_flash_v_scale(static_cast<int>(S))) return false;
            if (!tsg::h3_cudnn_attention_enabled() || !tsg_cudnn_sdpa_prepare(heads, S, D)) return false;
            tsg::H3FusedParams plain{};
            plain.kind = tsg::H3_FUSED_F16_GEMM;
            ggml_tensor* qkv = tsg::h3_fused_node(ctx, w->ne[1], x->ne[1], { w, x, nullptr }, plain);   // [3 * dim, rows], no bias
            p.kind = tsg::H3_FUSED_ATTENTION;
            p.a = static_cast<std::int32_t>(rot);
            p.b = static_cast<std::int32_t>(3 * D);
            p.c = static_cast<std::int32_t>(D);
            p.f0 = fp[0];
            p.f1 = fp[2];
            p.f2 = fp[1];
            const std::size_t f = sizeof(float), hs = static_cast<std::size_t>(3 * D) * f;
            ggml_tensor* merged = nullptr;
            if (sequences > 1 && tsg_cudnn_sdpa_prepare_batched(heads, S, D, sequences))
            {
                // q, k and v of every sequence as one view each: the node reads the batch from q's length over the tables'.
                auto whole = [&](int i) {
                    return ggml_view_3d(ctx, qkv, D, heads, rows, hs, qkv->nb[1], static_cast<std::size_t>(i) * D * f);
                };
                merged = tsg::h3_fused_node(ctx, D * heads, rows, { whole(0), whole(1), whole(2), nullptr, nullptr, cosT, sinT, bias }, p);
            }
            else
                for (std::int64_t b = 0; b < sequences; b++)
                {
                    auto part = [&](int i) {
                        return ggml_view_3d(ctx, qkv, D, heads, S, hs, qkv->nb[1],
                                            static_cast<std::size_t>(i) * D * f + static_cast<std::size_t>(b * S) * qkv->nb[1]);
                    };
                    ggml_tensor* one = tsg::h3_fused_node(ctx, D * heads, S, { part(0), part(1), part(2), nullptr, nullptr, cosT, sinT, bias }, p);
                    merged = merged == nullptr ? one : ggml_concat(ctx, merged, one, 1);
                }
            results = { merged };
            return true;
#else
            return false;
#endif
        }
        case FUSED_SCALED_RESIDUAL:
        {
            // Form 0: base, x, w, [bias], [scale]; form 1: base, x, w1, [b1], w2, [b2], [scale]; ip form, bits (1 biases, 2
            // scale). h3_vit_decode's fused residuals, F16 weights on cuBLAS F16: form 1 narrows fc1's [gate | value] with its
            // bias and SwiGLU into fc2's input. MiniMax-H3's decoder fuses a block whole or not at all, and only where cuDNN
            // takes its attention, so these do too.
            if (nip < 2 || ip[0] < 0 || ip[0] > 1) return false;
            if (!tsg::h3_cudnn_attention_enabled()) return false;
            const bool swiglu = ip[0] == 1, biased = (ip[1] & 1) != 0, scaled = (ip[1] & 2) != 0;
            if (ns != (swiglu ? 4 + (biased ? 2 : 0) : 3 + (biased ? 1 : 0)) + (scaled ? 1 : 0)) return false;
            int at = 0;
            ggml_tensor* base = in[static_cast<std::size_t>(at++)];
            ggml_tensor* x = in[static_cast<std::size_t>(at++)];
            const std::int64_t hidden = base->ne[0], rows = base->ne[1];
            if (!dit_rows(base) || !dit_rows(x) || x->ne[1] != rows) return false;
            auto f16 = [](const ggml_tensor* w) {
                return w->type == GGML_TYPE_F16 && ggml_is_contiguous(w) && w->ne[2] == 1 && w->ne[3] == 1;
            };
            ggml_tensor* w1 = in[static_cast<std::size_t>(at++)];            // form 0: the projection
            ggml_tensor* b1 = swiglu && biased ? in[static_cast<std::size_t>(at++)] : nullptr;
            ggml_tensor* w2 = swiglu ? in[static_cast<std::size_t>(at++)] : nullptr;
            ggml_tensor* bias = biased ? in[static_cast<std::size_t>(at++)] : nullptr;
            ggml_tensor* scale = scaled ? in[static_cast<std::size_t>(at++)] : nullptr;
            if (!f16(w1) || w1->ne[0] != x->ne[0]) return false;
            if (!swiglu && w1->ne[1] != hidden) return false;
            if (swiglu && (!f16(w2) || w1->ne[1] != 2 * w2->ne[0] || w2->ne[1] != hidden)) return false;
            if ((b1 != nullptr && !dit_vector(b1, w1->ne[1])) || (bias != nullptr && !dit_vector(bias, hidden))
                || (scale != nullptr && !dit_vector(scale, hidden)))
                return false;
            tsg::H3FusedParams plain{};
            plain.kind = tsg::H3_FUSED_F16_GEMM;
            ggml_tensor* mm = tsg::h3_fused_node(ctx, w1->ne[1], x->ne[1], { w1, x, nullptr }, plain);   // form 1: [2 * ffn, rows]
            if (swiglu)
            {
                tsg::H3FusedParams narrow{};
                narrow.kind = tsg::H3_FUSED_F16_GEMM;
                narrow.f0 = 1.0f;
                mm = tsg::h3_fused_node(ctx, w2->ne[1], mm->ne[1], { w2, mm, b1 }, narrow);
            }
            p.kind = tsg::H3_FUSED_SCALED_RESIDUAL;
            results = { tsg::h3_fused_node(ctx, hidden, rows, { base, mm, bias, scale }, p) };
            return true;
        }
        default:
            return false;
        }
    }
#endif

    // Calls visit(tensor) for every leaf that a delta-product node (tsg_delta_product.h) reaches through its object.
    template <typename Visit>
    void visit_delta_product(const tsg_delta_product& step, const Visit& visit)
    {
        for (const tsg_delta_product_sequence& q : step.sequences)
        {
            for (const tsg_delta_product_cells& c : { q.window, q.state, q.saved, q.history })
                if (c.leaf != nullptr) visit(c.leaf);
            if (q.follows != nullptr) visit(q.follows);
        }
    }

    // A step's input that a node reads through its object: contiguous, of this type and so many elements, and written before the run.
    [[maybe_unused]] bool own_input_leaf(TsgGraph* g, const ggml_tensor* t, ggml_type type, std::int64_t elements)
    {
        if (t == nullptr || t->type != type || !ggml_is_contiguous(t) || ggml_nelements(t) != elements) return false;
        const Leaf* leaf = leaf_of(g, t);
        return leaf != nullptr && leaf->role == LEAF_INPUT && !leaf->host_only;
    }

    // Cells of a state leaf with bytes of its own (bound to its device copy, or to its host bytes, when the graph is built), which a
    // node reads or writes through its object: the leaf, or a contiguous part of it (a recurrent state in its slot's backing buffer).
    template <typename Cells>
    bool own_cells(TsgGraph* g, ggml_tensor* t, std::int64_t floats, Cells& cells)
    {
        if (t == nullptr || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || ggml_nelements(t) != floats) return false;
        ggml_tensor* base = t->view_src != nullptr ? t->view_src : t;
        const Leaf* leaf = leaf_of(g, base);
        if (leaf == nullptr || leaf->role != LEAF_STATE || leaf->data == nullptr || leaf->host_only
            || leaf->bytes < tsg::kLeastStateDeviceCopyBytes)
            return false;
        cells = { base, t->view_src != nullptr ? t->view_offs : 0 };
        return true;
    }

    // GraphFusion.DeltaProduct and DeltaProductCommit on ggml_metal and ggml_cuda: a delta-product layer's whole mixer, every sequence's in
    // one node, and the commit of verify windows, all layers' in one (tsg_delta_product.h). A region the kernels do not take runs its ops.
    bool try_serve_delta_product(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip, const float* fp, int nfp, std::vector<ggml_tensor*>& results)
    {
        const bool commit = kind == FUSED_DELTA_PRODUCT_COMMIT;
        if (kind != FUSED_DELTA_PRODUCT && !commit) return false;
        // Ip: dk, dv, heads, updates, the taps, then of a sequence its rows and saved rows (0: no verify window), of a committed window also
        // the kept rows. Inputs: q, k, v, the gate, alpha, beta (the step's rows), the taps, dt, a and the norm's weight, of a layer; then of
        // each sequence its convolution window and state and, of a verify window, the saved planes and the history; and behind them, where the
        // windows branch, what the rows of each follow (tsg_delta_product_sequence::follows).
        const int each = commit ? 3 : 2, operands = commit ? 0 : 10;
        if (nip < 5 + each || (nip - 5) % each != 0 || nfp < (commit ? 1 : 3) || !tsg::delta_product_takes(ip[0], ip[1], ip[3], ip[4], ip[2])) return false;
#if defined(TSG_GGML_USE_METAL)
        if (g_backend_type == BACKEND_TYPE_METAL)
        {
            if (g->ranked || !tsg::metal_delta_product_available(graph_backend(g)) || !tsg::metal_graph_ops_available(graph_backend(g))) return false;
        }
        else
#endif
#if defined(TSG_GGML_USE_CUDA)
        if (g_backend_type == BACKEND_TYPE_CUDA)
        {
            if (!cuda_step_takes(CUDA_STEP_DELTA_NET)) return false;
        }
        else
#endif
            return false;
        const std::int64_t dk = ip[0], heads = ip[2], updates = ip[3], K = heads * dk, V = heads * ip[1], channels = K + updates * (K + V);
        tsg_delta_product d;
        d.heads = static_cast<int>(heads);
        std::int64_t rows = 0;
        int src = operands;
        const auto cells = [&](int i, std::int64_t floats, tsg_delta_product_cells& c) { return own_cells(g, node_at(g, s[i]), floats, c) && c.offset % 16 == 0; };
        for (int i = 5; i < nip; i += each)
        {
            const std::int64_t count = ip[i], room = ip[i + 1];
            tsg_delta_product_sequence q;
            if (count < 1 || count > INT32_MAX || src + (room != 0 ? 4 : 2) > ns || !cells(src, 3 * channels, q.window) || !cells(src + 1, dk * V, q.state)) return false;
            src += 2;
            if (room != 0)
            {
                if (count > tsg::kDeltaProductWindow || count > room || !cells(src, room * (channels + (1 + updates) * heads), q.saved)
                    || !cells(src + 1, (3 + count) * channels, q.history))
                    return false;
                src += 2;
            }
            if (commit && (room == 0 || ip[i + 2] < 1 || ip[i + 2] > count)) return false;
            q.rows = static_cast<int>(count);
            q.saved_rows = static_cast<int>(room);
            q.kept = commit ? static_cast<int>(ip[i + 2]) : 0;
            rows += count;
            d.sequences.push_back(q);
        }
        if (src != ns)
        {
            if (g_backend_type != BACKEND_TYPE_METAL || src + static_cast<int>(d.sequences.size()) != ns) return false;
            for (tsg_delta_product_sequence& q : d.sequences)
            {
                q.follows = node_at(g, s[src++]);
                if (!q.is_window() || !own_input_leaf(g, q.follows, GGML_TYPE_I32, commit ? q.kept : tsg::kDeltaProductTaps * q.rows)) return false;
            }
        }
        if (rows > INT32_MAX) return false;
        std::vector<ggml_tensor*> args;
        const std::int64_t widths[6] = { K, updates * K, updates * V, V, heads, updates * heads }, elements[4] = { 4 * channels, heads, heads, V };
        for (int i = 0; i < operands; i++)
        {
            ggml_tensor* t = node_at(g, s[i]);
            if (t->type != GGML_TYPE_F32 || (i < 6 ? t->nb[0] != sizeof(float) || t->ne[0] != widths[i] || t->ne[1] != rows || t->ne[2] != 1 || t->ne[3] != 1
                                                   : !ggml_is_contiguous(t) || ggml_nelements(t) != elements[i - 6]))
                return false;
#if defined(TSG_GGML_USE_CUDA)
            // Its kernels load the wide operands four floats at a time.
            if (g_backend_type == BACKEND_TYPE_CUDA && (i < 4 || i == 6 || i == 9) && (!f32_aligned(t) || (i < 4 && t->nb[1] % 16 != 0))) return false;
#endif
            args.push_back(t);
        }
        if (!commit) d.decay_min = fp[2];
        std::int64_t more = 0;   // rows that the node keeps for itself
#if defined(TSG_GGML_USE_METAL)
        if (!commit) more = tsg::metal_delta_product_rows(d);
#endif
        for (const tsg_delta_product_sequence& q : d.sequences)
            if (q.follows != nullptr) keep_indirect_graph_leaf(g, q.follows);
        g->delta_products.push_back(std::move(d));
        ggml_tensor* node = commit ? owned_node(g, TSG_DELTA_PRODUCT_COMMIT, 1, 1, 1, 1, args, static_cast<int>(heads), "a verify window's delta-product commit")
                                   : owned_node(g, TSG_DELTA_PRODUCT, V, rows + more, 1, 1, args, static_cast<int>(heads), "a delta-product mixer");
        tsg_dsv4_fused_desc& desc = g->owned_descs.back();
        desc.object = &g->delta_products.back();
        desc.f0 = commit ? 0.0f : fp[0];
        desc.f1 = commit ? fp[0] : fp[1];
#if defined(TSG_GGML_USE_CUDA)
        desc.cuda_compute = tsg::cuda_delta_product_run;
#endif
        if (commit)
        {
            g->effects.push_back(node);
            g->order.emplace_back(0, static_cast<int>(g->effects.size()) - 1);
            return true;
        }
        results = { ggml_view_2d(g->ctx, node, V, rows, node->nb[1], 0) };
        return true;
    }

#if defined(TSG_GGML_USE_METAL)
    // Calls visit(tensor) for every leaf that a delta-net step node (tsg_metal_gdn_step.h) reaches through its object.
    template <typename Visit>
    void visit_gdn_step(const tsg_metal_gdn_step& step, const Visit& visit)
    {
        for (const tsg_metal_gdn_layer& l : step.layers)
            for (const tsg_metal_gdn_cells& c : { l.window, l.state, l.saved, l.history })
                if (c.leaf != nullptr) visit(c.leaf);
    }

    // GraphFusion.DeltaNetStep on ggml_metal: a delta-net layer's whole mixer in a step of few rows a sequence, every sequence's in one
    // node (tsg_metal_gdn_step.h). A region the kernels do not take runs its ops.
    bool try_serve_gdn_step_metal(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip, const float* fp, int nfp, std::vector<ggml_tensor*>& results)
    {
        if (kind != FUSED_DELTA_NET_STEP || g_backend_type != BACKEND_TYPE_METAL || g->ranked || nip < 7 || nfp < 1) return false;
        if (!tsg::metal_gdn_step_available(graph_backend(g)) || !tsg::metal_graph_ops_available(graph_backend(g))) return false;
        // qkv, z, alpha, beta (the step's rows), the taps, dt, a, the norm's weight; then each sequence's convolution window and state and,
        // of its verify window, the saved rows and the history. Ip: dk, kHeads, dv, vHeads, the sigmoid gate, the taps, the verify windows
        // (0: a row of each sequence); then a window's rows and the room of its saved rows. Fp: eps.
        const std::int64_t windows = ip[6];
        const int each = windows != 0 ? 4 : 2;
        if (ns < 8 + each || (ns - 8) % each != 0 || windows < 0 || (windows != 0 && ns != 8 + 4 * windows) || nip < 7 + 2 * windows
            || (ns - 8) / each > tsg::kMetalGdnStepSequences || !tsg::metal_gdn_step_takes(ip[0], ip[2], ip[1], ip[3], ip[5]))
            return false;
        const std::int64_t width = ip[2], kHeads = ip[1], vHeads = ip[3], V = vHeads * width, channels = 2 * kHeads * width + V;
        if (windows == 0 && !tsg::metal_gdn_step_has_room(graph_backend(g), kHeads, vHeads)) return false;
        tsg_metal_gdn_step d;
        d.key_heads = static_cast<int>(kHeads);
        d.value_heads = static_cast<int>(vHeads);
        d.sigmoid_gate = ip[4] != 0;
        d.eps = fp[0];
        std::int64_t rows = 0;
        for (int i = 8; i < ns; i += each)
        {
            tsg_metal_gdn_layer layer;
            if (!own_cells(g, node_at(g, s[i]), 3 * channels, layer.window) || !own_cells(g, node_at(g, s[i + 1]), width * V, layer.state)) return false;
            if (windows != 0)
            {
                const std::int64_t *sizes = ip + 7 + 2 * ((i - 8) / 4), count = sizes[0], room = sizes[1];
                if (!tsg::metal_gdn_step_takes_window(count, room) || !own_cells(g, node_at(g, s[i + 2]), room * (channels + 2 * vHeads), layer.saved)
                    || !own_cells(g, node_at(g, s[i + 3]), (3 + count) * channels, layer.history))
                    return false;
                layer.rows = static_cast<int>(count);
                layer.saved_rows = static_cast<int>(room);
            }
            rows += layer.rows;
            d.layers.push_back(layer);
        }
        const std::int64_t widths[4] = { channels, V, vHeads, vHeads }, elements[4] = { 4 * channels, vHeads, vHeads, width };
        for (int i = 0; i < 8; i++)
        {
            const ggml_tensor* t = node_at(g, s[i]);
            if (t->type != GGML_TYPE_F32 || (i < 4 ? t->nb[0] != sizeof(float) || t->ne[0] != widths[i] || t->ne[1] != rows || t->ne[2] != 1 || t->ne[3] != 1
                                                   : !ggml_is_contiguous(t) || ggml_nelements(t) != elements[i - 4]))
                return false;
        }
        g->metal_gdn_steps.push_back(std::move(d));
        ggml_tensor* node = owned_node(g, windows != 0 ? TSG_METAL_GDN_WINDOWS : TSG_METAL_GDN_ROWS, V, windows != 0 ? 2 * rows : rows, 1, 1,
                                       { node_at(g, s[0]), node_at(g, s[1]), node_at(g, s[2]), node_at(g, s[3]), node_at(g, s[4]), node_at(g, s[5]), node_at(g, s[6]), node_at(g, s[7]) },
                                       0, "a step's delta-net mixer");
        g->owned_descs.back().object = &g->metal_gdn_steps.back();
        results = { ggml_view_3d(g->ctx, node, width, vHeads, rows, static_cast<std::size_t>(width) * sizeof(float), node->nb[1], 0) };
        return true;
    }

    // A sequence's own cache a node reads or writes through its object: a contiguous state leaf of this type with bytes of its own.
    bool own_cache_leaf(TsgGraph* g, const ggml_tensor* t, ggml_type type = GGML_TYPE_F16)
    {
        if (t == nullptr || t->type != type || !ggml_is_contiguous(t) || t->ne[3] != 1) return false;
        const Leaf* leaf = leaf_of(g, t);
        return leaf != nullptr && leaf->role == LEAF_STATE && leaf->data != nullptr && !leaf->host_only;
    }

    // A decode step's attention over several sequences, or the store of their K/V rows (GraphFusion.BatchedDenseDecodeAttention,
    // BatchedDecodeKvStores), on ggml_metal: one node each (tsg_metal_decode_attn.h) whose object names every sequence's own
    // cache window, mask and cell, where the regions' ops are a flash attention and two set_rows a sequence. A sequence's values
    // are those ops' bit for bit. A region the kernels do not take runs its ops.
    bool try_serve_decode_attention_metal(TsgGraph* g, int kind, const int* s, int ns, const float* fp, int nfp, std::vector<ggml_tensor*>& results)
    {
        if (kind != FUSED_BATCHED_DENSE_DECODE_ATTENTION && kind != FUSED_BATCHED_DECODE_KV_STORES) return false;
        if (g_backend_type != BACKEND_TYPE_METAL || !g->replayable || !tsg::metal_decode_attn_available(graph_backend(g))) return false;
        auto input = [g](const ggml_tensor* t, ggml_type type, std::int64_t elements) {
            if (t == nullptr || t->type != type || !ggml_is_contiguous(t) || ggml_nelements(t) != elements) return false;
            const Leaf* leaf = leaf_of(g, t);
            return leaf != nullptr && leaf->role == LEAF_INPUT && !leaf->host_only;
        };
        if (kind == FUSED_BATCHED_DECODE_KV_STORES)
        {
            // k [dk, kvHeads, n], v [dv, kvHeads, n], then each sequence's K cache, V cache and cell.
            const int n = (ns - 2) / 3;
            if (n < 2 || n > TSG_GDN_BATCH_MAX || ns != 2 + 3 * n) return false;
            ggml_tensor *k = node_at(g, s[0]), *v = node_at(g, s[1]);
            for (const ggml_tensor* t : { k, v })
                if (!f32_contiguous(t) || t->ne[1] != k->ne[1] || t->ne[2] != n || t->ne[3] != 1) return false;
            tsg_decode_kv_batch b;
            b.n = n;
            for (int i = 0; i < n; i++)
            {
                tsg_decode_kv_lane& l = b.lane[i];
                l = { node_at(g, s[2 + 3 * i]), node_at(g, s[3 + 3 * i]), node_at(g, s[4 + 3 * i]) };
                if (!own_cache_leaf(g, l.k) || !own_cache_leaf(g, l.v) || !input(l.cell, GGML_TYPE_I64, 1) || l.k->ne[0] != k->ne[0]
                    || l.v->ne[0] != v->ne[0] || l.k->ne[2] != k->ne[1] || l.v->ne[2] != k->ne[1] || l.k->ne[1] != l.v->ne[1])
                    return false;
            }
            for (int i = 0; i < n; i++)
                for (ggml_tensor* leaf : { b.lane[i].k, b.lane[i].v, b.lane[i].cell }) keep_indirect_graph_leaf(g, leaf);
            g->metal_kv_batches.push_back(b);
            ggml_tensor* node = owned_node(g, TSG_METAL_DECODE_KV_STORE, 1, 1, 1, 1, { k, v }, 0, "a batched K/V store");
            g->owned_descs.back().object = &g->metal_kv_batches.back();
            results = { node };
            return true;
        }
        // q [d, heads, n], then each sequence's K window, V window and mask.
        const int n = (ns - 1) / 3;
        if (n < 2 || n > TSG_GDN_BATCH_MAX || ns != 1 + 3 * n || nfp != 1 || !std::isfinite(fp[0])) return false;
        ggml_tensor* q = node_at(g, s[0]);
        if (!f32_contiguous(q) || q->ne[2] != n || q->ne[3] != 1) return false;
        // A window is a view of whole cells of the sequence's own cache.
        auto window = [g](const ggml_tensor* w, ggml_tensor*& cache, std::int64_t& first) {
            if (w == nullptr || w->op != GGML_OP_VIEW || w->view_src == nullptr || !own_cache_leaf(g, w->view_src)) return false;
            cache = w->view_src;
            if (w->ne[0] != cache->ne[0] || w->ne[2] != cache->ne[2] || w->ne[3] != 1 || w->nb[1] != cache->nb[1] || w->nb[2] != cache->nb[2]
                || w->view_offs % cache->nb[1] != 0)
                return false;
            first = static_cast<std::int64_t>(w->view_offs / cache->nb[1]);
            return first + w->ne[1] <= cache->ne[1];
        };
        tsg_decode_attn_batch b;
        b.n = n;
        for (int i = 0; i < n; i++)
        {
            tsg_decode_attn_lane& l = b.lane[i];
            const ggml_tensor *k = node_at(g, s[1 + 3 * i]), *v = node_at(g, s[2 + 3 * i]);
            std::int64_t first = 0;
            if (!window(k, l.k, l.first) || !window(v, l.v, first) || first != l.first || k->ne[1] != v->ne[1] || k->ne[2] != v->ne[2]
                || k->ne[1] % 32 != 0 || k->ne[2] != b.lane[0].k->ne[2] || v->ne[0] != b.lane[0].v->ne[0]
                || k->ne[0] != q->ne[0] || !tsg::metal_decode_attn_takes(q->ne[0], v->ne[0], q->ne[1], k->ne[2]))
                return false;
            l.keys = k->ne[1];
            l.mask = node_at(g, s[3 + 3 * i]);
            if (!input(l.mask, GGML_TYPE_F16, l.keys)) return false;
        }
        for (int i = 0; i < n; i++)
            for (ggml_tensor* leaf : { b.lane[i].k, b.lane[i].v, b.lane[i].mask }) keep_indirect_graph_leaf(g, leaf);
        g->metal_attn_batches.push_back(b);
        ggml_tensor* node = owned_node(g, TSG_METAL_DECODE_ATTENTION, b.lane[0].v->ne[0] * q->ne[1], n, 1, 1, { q }, 0, "a batched decode attention");
        g->owned_descs.back().object = &g->metal_attn_batches.back();
        g->owned_descs.back().f0 = fp[0];
        results = { node };
        return true;
    }

    // Whether two of a graph's state leaves are the same memory (a leaf may be made more than once).
    bool same_state(TsgGraph* g, const ggml_tensor* a, const ggml_tensor* b) { return a == b || leaf_of(g, a)->data == leaf_of(g, b)->data; }

    // GraphFusion.StepAttention on ggml_metal: the attention of a step of few rows a sequence, every sequence's in one node
    // (tsg_metal_step_attn.h), and GraphFusion.SelectedStepAttention, where each row sees the blocks it selects; GraphFusion.RingStepAttention,
    // a drafter's block over its rings, and GraphFusion.RingKeys, rows' keys and values into them alone, are the same node. A
    // region the kernels do not take runs its ops.
    bool try_serve_step_attention_metal(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip, const float* fp, int nfp,
                                        std::vector<ggml_tensor*>& results)
    {
        const bool selected = kind == FUSED_SELECTED_STEP_ATTENTION, dense = kind == FUSED_STEP_ATTENTION || selected;
        const bool ring = kind == FUSED_RING_STEP_ATTENTION, keys = kind == FUSED_RING_KEYS;
        if ((!dense && !ring && !keys) || g_backend_type != BACKEND_TYPE_METAL || g->ranked || nip != (selected ? 6 : dense ? 4 : 2) || nfp != (keys ? 4 : 5)) return false;
        if (!tsg::metal_step_attn_available(graph_backend(g)) || !tsg::metal_graph_ops_available(graph_backend(g))) return false;
        // q, k, v, the norms of q and k, the positions, the gates (where Ip says so) or a ring's spans; for keys alone k, v, their norm and
        // the positions, for a selection behind them the index queries and their norm; then each sequence's K and V caches and the cells of
        // its rows, for a selection its index. Ip: the rotary's columns and the sequences, for dense caches with whether there are gates
        // ahead of them and the cells the rows reach between them, for a selection those of a block and the blocks a row keeps behind these.
        // Fp: eps, the rotary's base, frequency scale and factor, the scores' scale (not for keys).
        const bool gated = dense && ip[0] != 0;
        const std::int64_t turned = ip[dense ? 1 : 0];
        const int shared = (keys ? 4 : ring || gated ? 7 : 6) + (selected ? 2 : 0), each = selected ? 4 : 3, n = (ns - shared) / each;
        if (n < 1 || n > tsg::kMetalStepAttnLanes || ns != shared + each * n || ip[nip - 1] != n || turned < 0 || turned > 4096) return false;
        if (selected && (ip[3] != tsg::kMetalStepAttnBlock || ip[4] < 1 || ip[4] > (1 << 20))) return false;
        enum { Q, K, V, Q_NORM, K_NORM, POSITIONS, LAST };
        static constexpr int kKeys[] = { K, V, K_NORM, POSITIONS };
        ggml_tensor* in[7] = {};
        for (int i = 0; i < shared - (selected ? 2 : 0); i++) in[keys ? kKeys[i] : i] = node_at(g, s[i]);
        ggml_tensor *asks = selected ? node_at(g, s[shared - 2]) : nullptr, *ask_norm = selected ? node_at(g, s[shared - 1]) : nullptr;
        tsg_metal_step_attn a;
        a.head_dim = static_cast<int>(in[K]->ne[0]);
        a.heads = keys ? 0 : static_cast<int>(in[Q]->ne[1]);
        a.kv_heads = static_cast<int>(in[K]->ne[1]);
        a.gated = gated;
        a.ring = !dense;
        a.spans = ring ? in[LAST] : nullptr;
        a.turned = static_cast<int>(turned);
        a.kept = selected ? static_cast<int>(ip[4]) : 0;
        a.eps = fp[0]; a.base = fp[1]; a.freq = fp[2]; a.amp = fp[3];
        if (!keys) a.scale = fp[4];
        std::int64_t rows = 0;
        for (int i = 0; i < n; i++)
        {
            const int* own = s + shared + each * i;
            tsg_metal_step_attn::Lane l{ node_at(g, own[0]), node_at(g, own[1]), node_at(g, own[2]), selected ? node_at(g, own[3]) : nullptr };
            if (!own_cache_leaf(g, l.k) || !own_cache_leaf(g, l.v) || l.cells == nullptr || !own_input_leaf(g, l.cells, GGML_TYPE_I64, l.cells->ne[0])
                || (selected && !own_cache_leaf(g, l.index)))
                return false;
            for (const auto& other : a.lanes)
                if (same_state(g, other.k, l.k) || same_state(g, other.v, l.v) || same_state(g, other.k, l.v) || same_state(g, other.v, l.k)) return false;
            rows += l.cells->ne[0];
            a.lanes.push_back(l);
        }
        a.window = dense ? ip[2] : a.lanes[0].k->ne[1];
        if ((ring && !own_input_leaf(g, a.spans, GGML_TYPE_I32, 2 * rows)) || !tsg::metal_step_attn_takes(a)) return false;
        // Rows of heads at any stride from one row to the next, the queries' heads (and the gates') at any from one head to the next.
        const auto heads_of = [&](const ggml_tensor* t, bool queries) {
            return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->ne[0] == a.head_dim && t->ne[1] == (queries ? a.heads : a.kv_heads) && t->ne[2] == rows
                && t->ne[3] == 1 && t->nb[1] == (queries ? in[Q]->nb[1] : static_cast<std::size_t>(a.head_dim) * sizeof(float));
        };
        const auto norm = [&](const ggml_tensor* t) { return f32_contiguous(t) && ggml_nelements(t) == a.head_dim; };
        if (!heads_of(in[K], false) || !heads_of(in[V], false) || !norm(in[K_NORM]) || !own_input_leaf(g, in[POSITIONS], GGML_TYPE_I32, rows)) return false;
        if (!keys && (!heads_of(in[Q], true) || !norm(in[Q_NORM]) || (gated && !heads_of(in[LAST], true)))) return false;
        if (selected && (!f32_contiguous(asks) || asks->ne[0] != tsg::kMetalStepAttnIndexWidth || asks->ne[1] != tsg::kMetalStepAttnIndexHeads || asks->ne[2] != rows
                         || asks->ne[3] != 1 || !f32_contiguous(ask_norm) || ggml_nelements(ask_norm) != asks->ne[0]))
            return false;
        for (const auto& l : a.lanes)
            for (ggml_tensor* leaf : { l.k, l.v, l.cells, l.index })
                if (leaf != nullptr) keep_indirect_graph_leaf(g, leaf);
        if (ring) keep_indirect_graph_leaf(g, a.spans);
        const std::int64_t width = static_cast<std::int64_t>(a.heads) * a.head_dim, behind = keys ? 0 : tsg::metal_step_attn_rows(a);
        g->metal_step_attns.push_back(std::move(a));
        ggml_tensor* node = nullptr;
        if (keys) node = owned_node(g, TSG_METAL_STEP_KEYS, 1, 1, 1, 1, { in[K], in[V], in[K_NORM], in[POSITIONS] }, 0, "a step's keys and values");
        else
        {
            std::vector<ggml_tensor*> operands(in, in + (gated ? 7 : 6));
            if (selected) operands.insert(operands.end(), { asks, ask_norm });
            node = owned_node(g, TSG_METAL_STEP_ATTENTION, width, rows + behind, 1, 1, operands, 0, "a step's attention");
        }
        g->owned_descs.back().object = &g->metal_step_attns.back();
        results = { keys ? node : ggml_view_2d(g->ctx, node, width, rows, node->nb[1], 0) };
        return true;
    }

    // GraphFusion.BatchedQsaKeys on ggml_metal: the rows' keys and those of the blocks they complete into every sequence's own cache.
    bool try_serve_index_keys_metal(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip, const float* fp, int nfp,
                                    std::vector<ggml_tensor*>& results)
    {
        const int n = (ns - 2) / 3;
        if (kind != FUSED_BATCHED_QSA_KEYS || g_backend_type != BACKEND_TYPE_METAL || g->ranked || n < 1 || ns != 2 + 3 * n || nip != 2 + n || nfp != 4) return false;
        if (!tsg::metal_step_attn_available(graph_backend(g)) || !tsg::metal_graph_ops_available(graph_backend(g))) return false;
        tsg_metal_step_index a;
        if (ip[0] < 0 || ip[0] > 4096 || ip[1] < 1 || ip[1] > 4096) return false;
        a.turned = static_cast<int>(ip[0]);
        a.ratio = static_cast<int>(ip[1]);
        a.eps = fp[0]; a.base = fp[1]; a.freq = fp[2]; a.amp = fp[3];
        ggml_tensor *raw = node_at(g, s[0]), *norm = node_at(g, s[1]);
        std::int64_t rows = 0;
        for (int i = 0; i < n; i++)
        {
            const std::int64_t blocks = ip[2 + i];
            tsg_metal_step_index::Lane l{ node_at(g, s[2 + 3 * i]), node_at(g, s[3 + 3 * i]), blocks > 0 ? node_at(g, s[4 + 3 * i]) : nullptr };
            if (!own_cache_leaf(g, l.cache) || l.cells == nullptr || !own_input_leaf(g, l.cells, GGML_TYPE_I64, l.cells->ne[0])
                || blocks < 0 || (blocks > 0 && !own_input_leaf(g, l.positions, GGML_TYPE_I32, blocks)))
                return false;
            for (const auto& other : a.lanes)
                if (same_state(g, other.cache, l.cache)) return false;
            rows += l.cells->ne[0];
            a.lanes.push_back(l);
        }
        if (!tsg::metal_step_index_takes(a) || !f32_contiguous(raw) || !f32_contiguous(norm) || 2 * raw->ne[0] != a.lanes[0].cache->ne[0] || ggml_nelements(raw) != raw->ne[0] * rows
            || ggml_nelements(norm) != raw->ne[0])
            return false;
        for (const auto& l : a.lanes)
            for (ggml_tensor* leaf : { l.cache, l.cells, l.positions })
                if (leaf != nullptr) keep_indirect_graph_leaf(g, leaf);
        g->metal_step_indexes.push_back(std::move(a));
        ggml_tensor* node = owned_node(g, TSG_METAL_STEP_INDEX_KEYS, 1, 1, 1, 1, { raw, norm }, 0, "a step's index keys");
        g->owned_descs.back().object = &g->metal_step_indexes.back();
        results = { node };
        return true;
    }

    // Several sequences' rows into or out of caches of their own (GraphFusion.SequenceRowWrites, SequenceRowReads) on ggml_metal:
    // one node (tsg_metal_decode_attn.h) that copies as ggml-metal's set_rows and get_rows do.
    bool try_serve_sequence_rows_metal(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip, std::vector<ggml_tensor*>& results)
    {
        if (kind != FUSED_SEQUENCE_ROW_WRITES && kind != FUSED_SEQUENCE_ROW_READS) return false;
        if (g_backend_type != BACKEND_TYPE_METAL || !g->replayable || nip != 1 || !tsg::metal_decode_attn_available(graph_backend(g))) return false;
        const bool write = kind == FUSED_SEQUENCE_ROW_WRITES;
        const int first = write ? 1 : 0, n = (ns - first) / 2;
        if (n < 1 || n > TSG_GDN_BATCH_MAX || ns != first + 2 * n || ip[0] < 0) return false;
        ggml_tensor* rows = write ? node_at(g, s[0]) : nullptr;
        if (write && (!f32_contiguous(rows) || rows->ne[1] != n || rows->ne[2] != 1 || rows->ne[3] != 1)) return false;
        tsg_decode_row_batch b;
        b.n = n;
        for (int i = 0; i < n; i++)
        {
            ggml_tensor *cache = node_at(g, s[first + 2 * i]), *cells = node_at(g, s[first + 2 * i + 1]);
            const Leaf* leaf = cells != nullptr ? leaf_of(g, cells) : nullptr;
            if (!own_cache_leaf(g, cache) || cache->ne[2] != 1 || leaf == nullptr || leaf->role != LEAF_INPUT || leaf->host_only
                || !ggml_is_contiguous(cells) || cells->type != (write ? GGML_TYPE_I64 : GGML_TYPE_I32) || (write && ggml_nelements(cells) != 1))
                return false;
            b.lane[i].cache = cache;
            b.lane[i].cells = cells;
            if (cache->ne[0] != b.lane[0].cache->ne[0] || ggml_nelements(cells) != ggml_nelements(b.lane[0].cells)) return false;
        }
        const std::int64_t cache_width = b.lane[0].cache->ne[0], width = write ? rows->ne[0] : ip[0];
        if (width < 1 || (write ? ip[0] : 0) + width > cache_width || cache_width >= (std::int64_t(1) << 31)) return false;
        for (int i = 0; i < n; i++)
            for (ggml_tensor* leaf : { b.lane[i].cache, b.lane[i].cells }) keep_indirect_graph_leaf(g, leaf);
        g->metal_row_batches.push_back(b);
        ggml_tensor* node = write
            ? owned_node(g, TSG_METAL_DECODE_ROW_WRITES, 1, 1, 1, 1, { rows }, static_cast<int>(ip[0]), "several sequences' rows into their caches")
            : owned_node(g, TSG_METAL_DECODE_ROW_READS, width, ggml_nelements(b.lane[0].cells) * n, 1, 1, {}, 0, "rows of several sequences' caches");
        g->owned_descs.back().object = &g->metal_row_batches.back();
        results = { node };
        return true;
    }
#endif

    // GraphFusion.NgramLayer on ggml_metal as one node (TSG_GRAPH_STEP_NGRAM).
    // False, and the region's own ops: few rows, other shapes, or a device without the kernels.
    bool try_lower_ngram(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip, const float* fp, int nfp, std::vector<ggml_tensor*>& results)
    {
        if (kind != FUSED_NGRAM_LAYER || g_backend_type != BACKEND_TYPE_METAL || nip < 5 || nfp < 2 || ns != 7 + nip - 4) return false;
#if defined(TSG_GGML_USE_METAL)
        if (g->ranked || g->wide_token_products || g->dit_regions > 0 || g->fast_convs > 0 || tsg::bonsai_any_transform()) return false;
        const std::int64_t hidden = ip[0], hc = ip[1], width = hidden * hc, history = (ip[2] - 1) * ip[3];
        if (hidden <= 0 || hc <= 0 || ip[2] < 2 || ip[3] < 1) return false;
        const auto floats = [](const ggml_tensor* t, std::int64_t n) { return f32_contiguous(t) && ggml_nelements(t) == n; };
        ggml_tensor *streams = node_at(g, s[0]), *key = node_at(g, s[1]), *value = node_at(g, s[2]);
        const tsg::MetalStepHc h{ hidden, hc, 32, ggml_nelements(value) / hidden };
        tsg::MetalStepNgram l;
        l.taps = ip[2];
        l.distance = ip[3];
        l.eps = fp[0];
        l.floor = fp[1];
        for (int i = 7; i < ns; i++)
        {
            ggml_tensor* past = node_at(g, s[i]);
            if (!own_cache_leaf(g, past, GGML_TYPE_F32) || ggml_nelements(past) != width * history) return false;
            l.sequences.push_back({ ip[4 + i - 7], past });
        }
        if (!floats(streams, width * h.rows) || !floats(key, width * h.rows) || !floats(value, hidden * h.rows) || !floats(node_at(g, s[3]), width) || !floats(node_at(g, s[4]), width)
            || !floats(node_at(g, s[5]), width) || !floats(node_at(g, s[6]), width * l.taps) || !tsg::metal_step_takes_ngram(h, l)
            || !tsg::metal_step_available(graph_backend(g), tsg::METAL_STEP_HC) || !tsg::metal_graph_ops_available(graph_backend(g)))
            return false;
        for (const auto& q : l.sequences) keep_indirect_graph_leaf(g, q.past);
        ggml_tensor* node = owned_node(g, TSG_GRAPH_STEP_NGRAM, width, h.rows + tsg::metal_step_ngram_rows(h, l), 1, 1,
                                       { streams, value, key, node_at(g, s[3]), node_at(g, s[4]), node_at(g, s[5]), node_at(g, s[6]) }, static_cast<int>(hidden), "a prompt's n-gram layer");
        g->metal_ngram_layers.push_back(std::move(l));
        g->owned_descs.back().i1 = static_cast<int>(hc);
        g->owned_descs.back().object = &g->metal_ngram_layers.back();
        // It moves the sequences' histories on: at its place in the program, whoever reads its output.
        g->effects.push_back(node);
        g->order.emplace_back(0, static_cast<int>(g->effects.size()) - 1);
        results = { ggml_view_2d(g->ctx, node, width, h.rows, node->nb[1], 0) };
        return true;
#else
        (void) g; (void) s; (void) ip; (void) fp; (void) results;
        return false;
#endif
    }

    // GraphFusion.DitAttention lowered on any backend (no tensor parallelism) as MiniMax-H3's native DiT graphs build it:
    // tsg::h3_attend, with the keys padded to 64 and the queries chunked on ggml-metal's tensor API (the per-graph mask
    // shared) and ggml's flash kernel or the explicit softmax elsewhere, exactly the nodes the region's ops build there.
    // The region's ops are numbered and not built. False (the ops are built) where the operands or the V scale are not
    // what h3_attend takes.
    bool try_lower_dit_attention(TsgGraph* g, int kind, const int* s, int ns, const float* fp, int nfp,
                                 std::vector<ggml_tensor*>& results)
    {
        if (kind != FUSED_DIT_ATTENTION || ns != 3 || nfp < 2) return false;
        ggml_tensor* q = node_at(g, s[0]);
        ggml_tensor* k = node_at(g, s[1]);
        ggml_tensor* v = node_at(g, s[2]);
        const std::int64_t D = q->ne[0], H = q->ne[1], S = q->ne[2];
        for (const ggml_tensor* t : { q, k, v })
            if (t->type != GGML_TYPE_F32 || t->ne[0] != D || t->ne[1] != H || t->ne[2] != S || t->ne[3] != 1 || t->nb[0] != sizeof(float))
                return false;
        if (D > INT32_MAX || H > INT32_MAX || S > INT32_MAX || S < 1) return false;
        // h3_attend derives V's power-of-two scale from the sequence; a region that asks for another runs its ops.
        if (fp[1] != tsg::h3_flash_v_scale(static_cast<int>(S))) return false;
        results = { tsg::h3_attend(g->ctx, graph_backend(g), q, k, v, static_cast<int>(D), static_cast<int>(H), static_cast<int>(S),
                                   fp[0], /*allowFlash*/ true, &g->flash_masks) };
        return results[0] != nullptr;
    }

    // A LoraLinear region on ggml_metal (a WideTokenProducts program) whose update costs less inside the base product
    // than beside it: y = [W | U] . [x ; D x], one GEMM of depth K + R. D [K, R] is the parts' downs side by side along
    // the rank; U [R, N] holds each slot's up in its part's rank columns of the slot's rows (zeros elsewhere), in the
    // weight's type. W itself is only read: it is concatenated with U each step, never changed or merged, and the update
    // stays U (D x), its terms summed after the weight's own. ggml-metal has no product that accumulates into a result,
    // so beside the base the update's expand writes an [N, rows] F32 delta the add reads again with the product (16 bytes
    // an element, plus the slots' concatenation for a stacked qkv); inside, the weight is copied once and the activations
    // once with the shrink. The region takes whichever moves fewer bytes, an extension's zero blocks counted as products
    // at about 25 multiply-adds a byte (the M5 Pro's GEMM rate over its memory bandwidth). A Q8_0, F16 or F32 weight
    // (ggml-metal concatenates those). A Q8_0 U rounds the update by Q8_0's step, a few 1e-3 of the update and so far
    // below the product's own rounding of its F16 activations. False: the region's ops run.
    // GraphFusion.HcMix and GraphFusion.HcScatter as upstream ggml's hyper-connection ops (ggml_dsv4_hc_pre_gated,
    // ggml_dsv4_hc_post), on every backend whose ggml runs them: the stream mix is one node instead of the region's
    // sigmoid, multiply, three stream adds and scale, and the scatter one instead of its outer-product matmul and add,
    // as llama.cpp's qwen4exp graph builds them. Asked last, so where neither ggml_cuda's nor Metal's own kernels
    // (tsg_metal_step.h: on the neural accelerators of an M5-class GPU) take the whole read or write.
    // TS_GGML_HC_OPS=0 keeps the region's ops (A/B).
    bool hc_ops_disabled()
    {
        static const bool off = [] {
            const char* e = std::getenv("TS_GGML_HC_OPS");
            return e != nullptr && e[0] == '0';
        }();
        return off;
    }

    bool try_lower_hc(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip, std::vector<ggml_tensor*>& results)
    {
        if ((kind != FUSED_HC_MIX && kind != FUSED_HC_SCATTER) || nip < 2 || hc_ops_disabled()) return false;
        const std::int64_t n = ip[0], hc = ip[1];
        if (n <= 0 || hc <= 0) return false;
        ggml_context* ctx = g->ctx;
        if (kind == FUSED_HC_MIX)
        {
            // the normed streams and the gates before their sigmoid, both [hc * n, T]; ip n, hc.
            if (ns != 2) return false;
            ggml_tensor* xn = node_at(g, s[0]);
            ggml_tensor* gates = node_at(g, s[1]);
            if (xn->type != GGML_TYPE_F32 || gates->type != GGML_TYPE_F32 || !ggml_is_contiguous(xn) || !ggml_is_contiguous(gates))
                return false;
            const std::int64_t width = n * hc, T = ggml_nelements(xn) / width;
            if (T <= 0 || ggml_nelements(xn) != width * T || ggml_nelements(gates) != width * T) return false;
            ggml_tensor* mixed = ggml_dsv4_hc_pre_gated(ctx, ggml_reshape_3d(ctx, xn, n, hc, T), ggml_reshape_3d(ctx, gates, n, hc, T),
                                                        1.0f / static_cast<float>(hc));
            if (!ggml_backend_supports_op(graph_backend(g), mixed)) return false;
#if defined(TSG_GGML_USE_CUDA)
            plan_hc_up_gemv(g, mixed, xn, gates, n, hc);
#endif
            results = { mixed };
            return true;
        }
        // the residual streams [hc * n, T], the block output [n, T] and the read's inject before its 1/hc scale [hc, T];
        // ip n, hc. stream_c += out * 2 * sigmoid(inject_c / hc).
        if (ns < 3 || ns > 5) return false;
        ggml_tensor* res = node_at(g, s[0]);
        ggml_tensor* b = node_at(g, s[1]);
        ggml_tensor* inject = node_at(g, s[2]);
        if (res->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || inject->type != GGML_TYPE_F32
            || !ggml_is_contiguous(res) || !ggml_is_contiguous(b))
            return false;
        const std::int64_t T = ggml_nelements(b) / n;
        if (T <= 0 || ggml_nelements(b) != n * T || ggml_nelements(res) != n * hc * T || inject->ne[0] != hc || ggml_nrows(inject) != T)
            return false;
        // The weights in the write's own shape already (a view of the read's projection): no node between the last scale and the
        // write, which ggml-cuda runs with the three operations before it as one kernel (hc_post_gate_ops).
        const bool shaped = inject->ne[0] == hc && inject->ne[1] == T && inject->ne[2] == 1 && inject->ne[3] == 1;
        ggml_tensor* w = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_scale(ctx, inject, 1.0f / static_cast<float>(hc))), 2.0f);
        ggml_tensor* out = ggml_dsv4_hc_post(ctx, ggml_reshape_2d(ctx, b, n, T), ggml_reshape_3d(ctx, res, n, hc, T),
                                             shaped ? w : ggml_reshape_2d(ctx, w, hc, T), nullptr);
        if (!ggml_backend_supports_op(graph_backend(g), out)) return false;
        results = { ggml_reshape_2d(ctx, out, n * hc, T) };
        return true;
    }

    bool try_lower_lora_linear(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip,
                               std::vector<ggml_tensor*>& results)
    {
#if defined(TSG_GGML_USE_METAL)
        if (kind != FUSED_LORA_LINEAR || g_backend_type != BACKEND_TYPE_METAL || !g->wide_token_products)
            return false;
        if (ns < 4 || (ns - 2) % 2 != 0 || nip < 2) return false;
        ggml_tensor* x = node_at(g, s[0]);
        ggml_tensor* w = node_at(g, s[1]);
        // With --diffusion-products int8 the base product takes the int8 route and the update stays unmerged in the same
        // kernel, as on CUDA's int8 route (int8_lora_gemm): one H3_FUSED_LORA_KCAT node (tsg::metal_wide_int8_lora_run).
        // Where its shapes do not fit (ranks or slots that are not whole 64-column tiles), the region's ops run: the update
        // beside the int8 product. Either way a [W | U] weight would be a computed operand the route does not take.
        // TS_METAL_INT8_LORA=beside keeps every update beside (as before the fused kernel; for A/B measurements).
        static const bool keepBeside = [] {
            const char* e = std::getenv("TS_METAL_INT8_LORA");
            return e != nullptr && std::strcmp(e, "beside") == 0;
        }();
        // The rotated INT8 form (int8rot_product): the base product from the weight's rotated rows, with the update unmerged
        // in the same kernel (tsg::metal_int8_rot_gemm_lora) where its ranks and slots are whole tiles and x is plain rows;
        // otherwise the region's ops run, the base product on the form and the update beside it.
        if (Int8RotOperands rot; int8rot_operands(g, w, x, rot))
        {
            const int parts = (ns - 2) / 2;
            const std::int64_t mask = ip[0], slotRows = ip[1] > 0 ? ip[1] : w->ne[1];
            if (keepBeside || rot.swiglu || parts < 1 || parts > 3 || mask <= 0 || mask >= 8) return false;
            std::int64_t ranks[3] = { 0, 0, 0 };
            const ggml_type ft = node_at(g, s[2])->type;
            bool whole = ft == GGML_TYPE_F16 || ft == GGML_TYPE_F32;
            for (int i = 0; i < parts && whole; i++)
            {
                const ggml_tensor *down = node_at(g, s[2 + 2 * i]), *up = node_at(g, s[3 + 2 * i]);
                whole = down->type == ft && up->type == ft && ggml_is_contiguous(down) && ggml_is_contiguous(up)
                    && down->ne[0] == w->ne[0] && up->ne[0] == down->ne[1] && up->ne[1] == slotRows;
                ranks[i] = down->ne[1];
            }
            if (!whole || !tsg::metal_int8_rot_lora_takes(x, w->ne[0], w->ne[1], slotRows, static_cast<int>(mask), ranks, parts))
                return false;
            const tsg::Int8Rot* weight = int8rot_rows(g, w, rot);
            if (weight == nullptr) return false;
            std::vector<ggml_tensor*> lora{ x };
            for (int i = 2; i < ns; i++) lora.push_back(node_at(g, s[i]));
            results = { tsg::h3_int8rot_lora_node(g->ctx, int8rot_tokens(g, x, false, weight->group), weight, x->ne[1], lora,
                                                   static_cast<int>(mask), slotRows, false) };
            g->dit_regions++;
            g->widest_product_rows = std::max(g->widest_product_rows, x->ne[1]);
            return true;
        }
        if (takes_dit_nodes(g) && tsg::metal_wide_int8_enabled(graph_backend(g))
            && tsg::metal_wide_int8_takes(w, x, g->wide_routes.min_rows))
        {
            if (keepBeside) return false;
            const int nparts = (ns - 2) / 2;
            const std::int64_t mask = ip[0], slotRows = ip[1] > 0 ? ip[1] : w->ne[1];
            if (nparts > 3 || mask < 0 || mask >= 8) return false;
            const ggml_tensor* downs[3] = {};
            const ggml_tensor* ups[3] = {};
            int slots[3] = {}, n = 0;
            for (int slot = 0; slot < 3 && n < nparts; slot++)
            {
                if ((mask & (1LL << slot)) == 0) continue;
                downs[n] = node_at(g, s[2 + 2 * n]);
                ups[n] = node_at(g, s[3 + 2 * n]);
                slots[n++] = slot;
            }
            if (n != nparts || !tsg::metal_wide_int8_lora_takes(w, x, g->wide_routes.min_rows, downs, ups, slots, n, slotRows))
                return false;
            std::vector<ggml_tensor*> srcs{ w, x };
            for (int i = 2; i < ns; i++) srcs.push_back(node_at(g, s[i]));
            tsg::H3FusedParams p{};
            p.kind = tsg::H3_FUSED_LORA_KCAT;
            p.a = static_cast<std::int32_t>(mask);
            p.b = static_cast<std::int32_t>(slotRows);
            results = { tsg::h3_fused_node(g->ctx, w->ne[1], x->ne[1], srcs, p) };
            return true;
        }
        const int parts = (ns - 2) / 2;
        const std::int64_t K = w->ne[0], N = w->ne[1], T = x->ne[1];
        const std::int64_t mask = ip[0], slotRows = ip[1] > 0 ? ip[1] : N;
        if (slotRows <= 0 || N % slotRows != 0 || N / slotRows > 3) return false;
        const int slots = static_cast<int>(N / slotRows);
        // Every slot has its part (a stacked qkv whose adapter leaves a third alone keeps its ops).
        if (parts != slots || mask != (1LL << slots) - 1) return false;
        if (w->type != GGML_TYPE_Q8_0 && w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_F32) return false;
        if (!ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1 || K % 32 != 0) return false;
        if (x->type != GGML_TYPE_F32 || x->ne[0] != K || x->ne[2] != 1 || x->ne[3] != 1 || x->nb[0] != sizeof(float)) return false;
        std::vector<ggml_tensor*> downs, ups;
        std::int64_t R = 0;
        for (int i = 0; i < parts; i++)
        {
            ggml_tensor* down = node_at(g, s[2 + 2 * i]);
            ggml_tensor* up = node_at(g, s[3 + 2 * i]);
            if ((down->type != GGML_TYPE_F16 && down->type != GGML_TYPE_F32) || up->type != down->type
                || (i > 0 && down->type != downs[0]->type) || !ggml_is_contiguous(down) || !ggml_is_contiguous(up)
                || down->ne[0] != K || up->ne[0] != down->ne[1] || up->ne[1] != slotRows || down->ne[2] != 1 || up->ne[2] != 1)
                return false;
            R += down->ne[1];
            downs.push_back(down);
            ups.push_back(up);
        }
        if (R % 32 != 0) return false;
        const double wb = static_cast<double>(ggml_type_size(w->type)) / ggml_blck_size(w->type);
        // Beside: the expand's write, the add's two reads and write; the slots' concatenation (2 k slots of rows read and
        // written for k = 2 .. slots). Inside: W read and written with U, the GEMM's extra read of U; the activations and
        // the shrink read and written once; U built from the ups (cast, placed, quantized); the zero blocks' products.
        const double beside = 16.0 * N * T + 8.0 * slotRows * T * (slots * (slots + 1) / 2 - 1);
        const double inside = 2.0 * wb * K * N + 2.0 * wb * R * N + 8.0 * (K + R) * T + 20.0 * R * N
                              + static_cast<double>(slots - 1) * R / slots * N * T / 25.0;
        if (inside >= beside) return false;
        ggml_context* ctx = g->ctx;
        ggml_tensor* D = downs[0];
        for (int i = 1; i < parts; i++) D = ggml_concat(ctx, D, downs[static_cast<std::size_t>(i)], 1);
        ggml_tensor* U = nullptr;
        std::int64_t at = 0;
        for (int i = 0; i < parts; i++)
        {
            ggml_tensor* u = ups[static_cast<std::size_t>(i)];
            const std::int64_t r = u->ne[0];
            if (u->type != GGML_TYPE_F32) u = ggml_cast(ctx, u, GGML_TYPE_F32);
            if (parts > 1) u = ggml_pad_ext(ctx, u, static_cast<int>(at), static_cast<int>(R - at - r), 0, 0, 0, 0, 0, 0);
            at += r;
            U = U == nullptr ? u : ggml_concat(ctx, U, u, 1);
        }
        if (w->type != GGML_TYPE_F32) U = ggml_cpy(ctx, U, ggml_new_tensor_2d(ctx, w->type, R, N));
        ggml_tensor* shrunk = tsg_mul_mat(ctx, D, x);   // [R, T]
        ggml_prec_set_acc(shrunk, GGML_PREC_F32);
        ggml_tensor* y = tsg_mul_mat(ctx, ggml_concat(ctx, w, U, 0), ggml_concat(ctx, x, shrunk, 0));
        results = { y };
        return true;
#else
        (void)g; (void)kind; (void)s; (void)ns; (void)ip; (void)nip; (void)results;
        return false;
#endif
    }

    // GraphFusion.AdaLnModulate (its RMSNorm form) and GatedResidual of a WideTokenProducts program, lowered to the DiT
    // offload's segment nodes (tsg::H3_FUSED_SEG_MODULATE / H3_FUSED_SEG_RESIDUAL) where nothing serves them: always on
    // ggml_metal, which has no fused stages, and on ggml_cuda where try_serve_in_graph declined (a segment table longer than
    // its kernels take: an edit's packed [text | references | target], whose text alternates with each picture's block).
    // The region's ops modulate each segment as a view, a MUL and two ADDs (one MUL and one ADD for a residual) and join the
    // segments with CONCATs, each of which copies all the rows before it again: in the A40's 3-picture sticker edit
    // 1.6 s of a 7.3 s step. Here the norm stays ggml's own nodes, RMS_NORM and the MUL by its weight (and a residual's bias
    // and delta its ADDs) exactly as the ops build them, and one node does each row's segment arithmetic in the ops' order,
    // each multiply and each add rounded on its own: (n + n * scale) + shift, base + update * gate. The values are the
    // ops' bit for bit. False (the ops are built) for the layer-norm form, a table the host cannot read or of more than
    // kH3SegmentNodeMax segments, operands that are not F32 rows, a rank's graph, a graph off those backends, or
    // TS_DIT_SEGMENT_NODES=0.
    bool try_lower_dit_segments(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip, const float* fp, int nfp,
                                std::vector<ggml_tensor*>& results)
    {
        if (kind != FUSED_ADALN_MODULATE && kind != FUSED_GATED_RESIDUAL) return false;
        if (!g->wide_token_products || !takes_dit_nodes(g)) return false;
        static const bool off = [] {
            const char* e = std::getenv("TS_DIT_SEGMENT_NODES");
            return e != nullptr && e[0] == '0';
        }();
        if (off) return false;
        bool backend = false;
#if defined(TSG_GGML_USE_METAL)
        if (g_backend_type == BACKEND_TYPE_METAL) backend = tsg::metal_dit_segments_available(graph_backend(g));
#endif
#if defined(TSG_GGML_USE_CUDA)
        // The offload runs the nodes only with the fused stages on.
        if (g_backend_type == BACKEND_TYPE_CUDA) backend = tsg::h3_fused_enabled();
#endif
        if (!backend) return false;
        std::vector<ggml_tensor*> in(static_cast<std::size_t>(ns));
        for (int i = 0; i < ns; i++) in[static_cast<std::size_t>(i)] = node_at(g, s[i]);
        ggml_context* ctx = g->ctx;
        tsg::H3FusedParams p{};
        if (kind == FUSED_ADALN_MODULATE)
        {
            // x, the norm weight, mods, the segment table; ip shift, scale; fp eps. The layer-norm form (ip[2] = 1, no
            // weight) keeps its ops.
            if (ns != 4 || nip < 2 || (nip > 2 && ip[2] != 0) || nfp < 1) return false;
            ggml_tensor *x = in[0], *w = in[1], *mods = in[2];
            const std::int64_t hidden = x->ne[0], rows = x->ne[1];
            if (x->type != GGML_TYPE_F32 || x->ne[2] != 1 || x->ne[3] != 1 || !dit_rows(mods) || mods->ne[0] != hidden
                || ip[0] < 0 || ip[1] < 0 || rows < 1 || hidden > INT32_MAX || rows > INT32_MAX)
                return false;
            HostSegments* segs = host_segment_table(g, in[3], rows, mods->ne[1], std::max(ip[0], ip[1]), tsg::kH3SegmentNodeMax);
            if (segs == nullptr) return false;
            // The region's first ops, as build_op makes them (OP_RMS_NORM, OP_MUL).
            ggml_tensor* n = ggml_mul(ctx, ggml_rms_norm(ctx, x, fp[0]), w);
            if (!dit_rows(n) || n->ne[0] != hidden || n->ne[1] != rows) return false;
            p.kind = tsg::H3_FUSED_SEG_MODULATE;
            p.a = static_cast<std::int32_t>(ip[0]);
            p.b = static_cast<std::int32_t>(ip[1]);
            p.segments = segs->segs.data();
            p.nseg = static_cast<std::int32_t>(segs->segs.size() / 4);
            results = { tsg::h3_fused_node(ctx, hidden, rows, { n, mods }, p) };
        }
        else
        {
            // base, mm, [bias], [delta], mods, the segment table; ip gate, bias, delta.
            const bool hasBias = nip > 1 && ip[1] != 0, hasDelta = nip > 2 && ip[2] != 0;
            if (nip < 1 || ns != 4 + (hasBias ? 1 : 0) + (hasDelta ? 1 : 0) || ip[0] < 0) return false;
            int at = 0;
            ggml_tensor* base = in[static_cast<std::size_t>(at++)];
            ggml_tensor* update = in[static_cast<std::size_t>(at++)];
            ggml_tensor* bias = hasBias ? in[static_cast<std::size_t>(at++)] : nullptr;
            ggml_tensor* delta = hasDelta ? in[static_cast<std::size_t>(at++)] : nullptr;
            ggml_tensor* mods = in[static_cast<std::size_t>(at++)];
            ggml_tensor* table = in[static_cast<std::size_t>(at++)];
            const std::int64_t hidden = base->ne[0], rows = base->ne[1];
            if (!dit_rows(base) || !dit_rows(mods) || mods->ne[0] != hidden || rows < 1 || hidden > INT32_MAX || rows > INT32_MAX)
                return false;
            HostSegments* segs = host_segment_table(g, table, rows, mods->ne[1], ip[0], tsg::kH3SegmentNodeMax);
            if (segs == nullptr) return false;
            // The update as the region's ops make it: mm (+ bias), then delta + that.
            if (bias != nullptr) update = ggml_add(ctx, update, bias);
            if (delta != nullptr) update = ggml_add(ctx, delta, update);
            if (!dit_rows(update) || update->ne[0] != hidden || update->ne[1] != rows) return false;
            p.kind = tsg::H3_FUSED_SEG_RESIDUAL;
            p.a = static_cast<std::int32_t>(ip[0]);
            p.segments = segs->segs.data();
            p.nseg = static_cast<std::int32_t>(segs->segs.size() / 4);
            results = { tsg::h3_fused_node(ctx, hidden, rows, { base, mods, update }, p) };
        }
        g->dit_regions++;
        return true;
    }

    // GraphFusion.PairRotary (a rotary embedding of interleaved pairs from tables, its results half-split: Qwen-Image-2.1's
    // q and k), lowered on every backend. The region's ops read the pairs through stride-2 views [1, D/2, heads, rows] whose
    // rows hold ONE value: four MULs, a SUB and an ADD over them and a CONCAT. ggml-metal's binary kernels dispatch a
    // threadgroup a row, so each of those nodes cost about 8 ms on an M5 Pro for a 1024x1024 picture's 8.5 million values
    // (2.9 s of a 7.8 s Qwen-Image-2.1-Turbo step, q and k of 32 blocks); ggml-cpu pays its per-row setup for every value.
    //   node   one H3_FUSED_PAIR_ROTARY node of the DiT offload, a thread a pair: on ggml_metal (tsg_metal_dit_segments.h)
    //          and, in a program whose run already takes the offload (WideTokenProducts), on ggml_cuda
    //          (tsg_cuda_h3_fused.cu), where it is one launch for the ops' seven.
    //   rows   rows of D/2 values on ggml's own kernels: one copy splits the pairs (the transpose of x viewed [2, pairs],
    //          which ggml's copy kernels read at any stride), each table multiplies both halves in one MUL, and the SUB,
    //          the ADD and the CONCAT are the ops'. Six kernels for the ops' seven: what a ggml_metal graph that cannot
    //          hold the node takes (a rank's graph of a ranked run, a graph with TensorSharp's own graph ops).
    // Either way each of the four products and the two sums is rounded on its own, in the ops' operand order: the ops'
    // values bit for bit. False (the ops are built) for operands that are not F32 x [D, heads, rows] and tables [D/2, rows],
    // all contiguous, and on a backend that runs the ops as fast.
    bool try_lower_pair_rotary(TsgGraph* g, int kind, const int* s, int ns, std::vector<ggml_tensor*>& results)
    {
        if (kind != FUSED_PAIR_ROTARY || ns != 3) return false;
        ggml_tensor *x = node_at(g, s[0]), *cos_t = node_at(g, s[1]), *sin_t = node_at(g, s[2]);
        const std::int64_t d = x->ne[0], heads = x->ne[1], rows = x->ne[2], half = d / 2;
        if (x->type != GGML_TYPE_F32 || x->ne[3] != 1 || d < 2 || d % 2 != 0 || !ggml_is_contiguous(x)) return false;
        for (const ggml_tensor* t : { cos_t, sin_t })
            if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[0] != half || t->ne[1] != rows || t->ne[2] != 1 || t->ne[3] != 1)
                return false;
        ggml_context* ctx = g->ctx;
#if defined(TSG_GGML_USE_METAL)
        // A node of the DiT offload's, so the run takes dit_offload_compute: not in a rank's graph (a ranked run executes
        // ggml's nodes alone) nor beside TensorSharp's own graph ops (owned_node), which that run does not execute.
        if (g_backend_type == BACKEND_TYPE_METAL && takes_dit_nodes(g) && g->owned_nodes == 0 && !g->token_int8_activations
            && heads <= INT32_MAX && tsg::metal_dit_segments_available(graph_backend(g)))
        {
            tsg::H3FusedParams p{};
            p.kind = tsg::H3_FUSED_PAIR_ROTARY;
            p.a = static_cast<std::int32_t>(heads);
            results = { ggml_reshape_3d(ctx, tsg::h3_fused_node(ctx, d * heads, rows, { x, cos_t, sin_t }, p), d, heads, rows) };
            g->dit_regions++;
            return true;
        }
#endif
#if defined(TSG_GGML_USE_CUDA)
        // The same node on ggml_cuda (tsg_cuda_h3_fused.cu) in a program whose run already takes the DiT offload
        // (WideTokenProducts): one launch for the ops' seven.
        if (g_backend_type == BACKEND_TYPE_CUDA && g->wide_token_products && takes_dit_nodes(g) && heads <= INT32_MAX
            && tsg::h3_fused_enabled())
        {
            tsg::H3FusedParams p{};
            p.kind = tsg::H3_FUSED_PAIR_ROTARY;
            p.a = static_cast<std::int32_t>(heads);
            results = { ggml_reshape_3d(ctx, tsg::h3_fused_node(ctx, d * heads, rows, { x, cos_t, sin_t }, p), d, heads, rows) };
            g->dit_regions++;
            return true;
        }
#endif
        // The rows only where ggml's kernels run them faster than the ops' rows of one value: on ggml_metal (5.9 against 48 ms
        // a rotation of [128, 32, 4135] on an M5 Pro), for a graph that takes no node. ggml-cpu runs both alike (19 ms: the
        // copy that splits the pairs costs what the wider rows save) and ggml-cuda the ops a little faster (1.27 against
        // 1.42 ms on an RTX PRO 4000 Blackwell: its elementwise kernels do not mind the row width), so they keep the ops,
        // as does ggml_vulkan, where the rows are not measured.
        if (g_backend_type != BACKEND_TYPE_METAL) return false;
        const std::int64_t pairs = half * heads * rows;
        // [pairs, 2]: every pair's first value, then every pair's second.
        ggml_tensor* split = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, x, 2, pairs))), half, heads, rows, 2);
        ggml_tensor* by_cos = ggml_mul(ctx, split, ggml_reshape_4d(ctx, cos_t, half, 1, rows, 1));   // [e cos | o cos]
        ggml_tensor* by_sin = ggml_mul(ctx, split, ggml_reshape_4d(ctx, sin_t, half, 1, rows, 1));   // [e sin | o sin]
        const auto part = [&](ggml_tensor* t, int i) {
            return ggml_view_3d(ctx, t, half, heads, rows, t->nb[1], t->nb[2], static_cast<std::size_t>(i) * static_cast<std::size_t>(pairs) * sizeof(float));
        };
        ggml_tensor* even = ggml_sub(ctx, part(by_cos, 0), part(by_sin, 1));
        ggml_tensor* odd = ggml_add(ctx, part(by_cos, 1), part(by_sin, 0));
        results = { ggml_concat(ctx, even, odd, 0) };
        return true;
    }

    // GraphFusion.DeltaNetPrompt on ggml_metal as one node for the rows of a prompt, more than a step's kernels take (tsm_moe.h).
    // False, and the region's own ops: other shapes, or a device without the kernels.
    bool try_serve_gdn_prompt_metal(TsgGraph* g, int kind, const int* s, int ns, const std::int64_t* ip, int nip, const float* fp, int nfp, std::vector<ggml_tensor*>& results)
    {
        // qkv, z, alpha, beta, conv kernel, dt, a, norm weight, conv window, recurrent state; ip dk, kHeads, dv, vHeads, gate
        // (1 sigmoid, 0 SiLU), conv width; fp eps.
        if (kind != FUSED_DELTA_NET_PROMPT || g_backend_type != BACKEND_TYPE_METAL || g->ranked || ns != 10 || nip < 6 || nfp < 1) return false;
#if defined(TSG_GGML_USE_METAL)
        const std::int64_t T = node_at(g, s[0])->ne[1];
        if (T < kPromptRows || !tsg::metal_graph_ops_available(graph_backend(g))) return false;
        const int dk = static_cast<int>(ip[0]), kh = static_cast<int>(ip[1]), dv = static_cast<int>(ip[2]), vh = static_cast<int>(ip[3]), width = static_cast<int>(ip[5]);
        if (!tsm::gdn_prompt_supported(graph_backend(g), dk, dv, kh, vh, width)) return false;
        const std::int64_t V = static_cast<std::int64_t>(vh) * dv, channels = 2 * static_cast<std::int64_t>(kh) * dk + V;
        const std::int64_t elements[10] = { channels * T, V * T, vh * T, vh * T, width * channels, vh, vh, dv, (width - 1) * channels, dk * V };
        for (int i = 0; i < 10; i++)
        {
            const ggml_tensor* t = node_at(g, s[i]);
            if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || ggml_nelements(t) != elements[i]) return false;
        }
        // In blocks on the tensor API, where the products that feed it write the halves it reads. They are twins of the F32 products, which
        // go unless something else reads them; and its outputs' rows are F32 unless a dense product takes them as halves (dense_rows).
        const tsg::MetalStepGdn blocks{ kh, vh, T };
        if (tsg::metal_step_takes_part(tsg::METAL_STEP_DELTA_NET) && tsg::metal_step_takes_gdn(blocks) && tsg::metal_step_gdn_runs(graph_backend(g)))
        {
            const auto as_halves = [&](ggml_tensor* t) {
                ggml_tensor* p = t->view_src != nullptr ? t->view_src : t;
                if (owned_kind(p) != TSG_GRAPH_DENSE_ROWS || p->type != GGML_TYPE_F32 || p->src[1]->type != GGML_TYPE_F16 || owned_desc(p)->i1 != 0 || t->view_offs != 0
                    || ggml_nelements(t) != ggml_nelements(p))
                    return t;
                return owned_node(g, TSG_GRAPH_DENSE_ROWS, p->ne[0], p->ne[1], 1, 1, { p->src[0], p->src[1] }, 0, "a dense product", GGML_TYPE_F16);
            };
            ggml_tensor* scan = owned_node(g, TSG_GRAPH_GDN_BLOCKS, V, tsg::metal_step_gdn_rows(blocks), 1, 1, { as_halves(node_at(g, s[0])), node_at(g, s[2]), node_at(g, s[3]),
                node_at(g, s[4]), node_at(g, s[5]), node_at(g, s[6]), node_at(g, s[8]), node_at(g, s[9]) }, kh, "a prompt's delta-net recurrence", GGML_TYPE_F16);
            tsg_dsv4_fused_desc& d = g->owned_descs.back();
            d.i1 = vh;
            d.i2 = static_cast<int>(T);
            d.f0 = fp[0];
            g->effects.push_back(scan);
            g->order.emplace_back(0, static_cast<int>(g->effects.size()) - 1);
            ggml_tensor* y = owned_node(g, TSG_GRAPH_GDN_OUTPUTS, V, T, 1, 1, { scan, as_halves(node_at(g, s[1])), node_at(g, s[7]) }, vh, "a prompt's delta-net outputs");
            g->owned_descs.back().i1 = static_cast<int>(T);
            g->owned_descs.back().i2 = ip[4] != 1 ? 1 : 0;
            g->owned_descs.back().f0 = fp[0];
            results = { ggml_reshape_3d(g->ctx, y, dv, vh, T) };
            return true;
        }
        ggml_tensor* node = owned_node(g, tsm::TSG_METAL_GDN_PROMPT, V, tsm::gdn_prompt_rows(T, kh, vh), 1, 1,
                                       { node_at(g, s[0]), node_at(g, s[1]), node_at(g, s[2]), node_at(g, s[3]), node_at(g, s[4]), node_at(g, s[5]), node_at(g, s[6]), node_at(g, s[7]),
                                         node_at(g, s[8]), node_at(g, s[9]) }, kh, "a prompt's delta-net mixer");
        g->owned_descs.back().i1 = vh;
        g->owned_descs.back().i2 = ip[4] != 1 ? 1 : 0;
        g->owned_descs.back().f0 = fp[0];
        // It updates the layer's states: at its place in the program, whoever reads its output.
        g->effects.push_back(node);
        g->order.emplace_back(0, static_cast<int>(g->effects.size()) - 1);
        results = { ggml_view_3d(g->ctx, node, dv, vh, T, static_cast<std::size_t>(dv) * sizeof(float), node->nb[1], 0) };
        return true;
#else
        (void) s; (void) fp; (void) results;
        return false;
#endif
    }

    // A region that `results` compute opens: until it ends its own ops are numbered, not built. `effects`: how many the graph had before
    // the region's nodes were made. (The leaves that a node reads through its object are effects too, keep_indirect_graph_leaf; they
    // run nothing: Inkling 2's convolution over several sequences stayed out of a prompt step that nobody reads.)
    void open_served(TsgGraph* g, int kind, std::vector<ggml_tensor*>&& results, std::size_t effects)
    {
        const bool placed = std::any_of(g->effects.begin() + static_cast<std::ptrdiff_t>(effects), g->effects.end(),
                                        [](const ggml_tensor* effect) { return !ggml_op_is_empty(effect->op); });
        g->regions.push_back({ kind, std::move(results), placed });
        g->open_regions.push_back(static_cast<int>(g->regions.size()) - 1);
        g->serving = g->open_regions.back();
    }

    // The served region's end: the nodes made when it opened are its results.
    void finish_region(TsgGraph* g, const int* results, int nresults)
    {
        const ServedRegion& served = g->regions[static_cast<std::size_t>(g->serving)];
        if (nresults != static_cast<int>(served.results.size()))
            throw std::runtime_error("graph builder: a served region closes with " + std::to_string(nresults) + " results, its kind has "
                                     + std::to_string(served.results.size()));
        for (int i = 0; i < nresults; i++)
        {
            if (results[i] < 0 || results[i] >= static_cast<int>(g->nodes.size()))
                throw std::runtime_error("graph builder: a fused region's result is not a node");
            g->nodes[static_cast<std::size_t>(results[i])] = served.results[static_cast<std::size_t>(i)];
            g->skipped[static_cast<std::size_t>(results[i])] = 0;
        }
    }

    // ggml-cpu (ggml_ops_cpu_graph.h): weights only products read go into its repacked layout, and the graph's widest
    // weight product picks the thread pool that runs it.
    void bind_cpu_weights(TsgGraph* g)
    {
        std::vector<tsg::CpuWeightLeaf> weights;
        std::vector<Leaf*> of;
        for (Leaf& leaf : g->leaves)
        {
            if (leaf.role != LEAF_WEIGHT || leaf.data == nullptr || leaf.host_only) continue;
            weights.push_back({ leaf.tensor, leaf.data, resolve_upload_source(leaf.data) });
            of.push_back(&leaf);
        }
        std::vector<char> bound;
        g->repacked = tsg::cpu_repack_bind(g->graph, weights, bound);
        for (std::size_t i = 0; i < of.size(); i++)
            of[i]->repacked = bound[i] != 0;

        // A weight product: ggml's MUL_MAT / MUL_MAT_ID of a weight (or a row block of one), or TensorSharp's product of
        // one (tsg::cpu_weight_product: a custom op over the weight, or over its F32 conversion, and the activations).
        std::unordered_map<const ggml_tensor*, int> is_weight;
        for (const tsg::CpuWeightLeaf& w : weights) is_weight[w.tensor] = 1;
        auto weight_operand = [&](const ggml_tensor* t) {
            if (t != nullptr && t->op == GGML_OP_CUSTOM) t = t->src[0];
            if (t != nullptr && t->view_src != nullptr) t = t->view_src;
            return t != nullptr && is_weight.find(t) != is_weight.end();
        };
        g->product_rows = 0;
        for (int i = 0; i < ggml_graph_n_nodes(g->graph); i++)
        {
            const ggml_tensor* node = ggml_graph_node(g->graph, i);
            if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID && node->op != GGML_OP_CUSTOM) continue;
            const ggml_tensor* x = node->src[1];
            if (x == nullptr || !weight_operand(node->src[0])) continue;
            const std::int64_t rows = node->op == GGML_OP_MUL_MAT_ID ? x->ne[2] * x->ne[3] : x->ne[1] * x->ne[2] * x->ne[3];
            g->product_rows = std::max(g->product_rows, rows);
        }
    }

    // Bind the leaves, then let the graph's own allocator place every other tensor.
    // A graph that replays on a discrete GPU (CUDA, Vulkan) keeps the inputs every run uploads (INPUT leaves in compute
    // memory that the graph reads) in one device buffer of its own, outside the allocator, and each run copies their host
    // bytes into one pinned block and sends it in one copy (upload_run_inputs): each input had been its own synchronous
    // copy, 515 of them, each waited on with the device idle, in a 64-sequence LFM3-1.7B decode step (B0 census, A40). The
    // device bytes are the same. One-shot graphs (prompt chunks: a few inputs) keep the allocator's memory.
    void pack_run_inputs(TsgGraph* g)
    {
        if (!g->replayable || (g_backend_type != BACKEND_TYPE_CUDA && g_backend_type != BACKEND_TYPE_VULKAN))
            return;
        std::unordered_map<const ggml_tensor*, bool> read;
        for (int i = 0; i < g->graph->n_leafs; i++) read[g->graph->leafs[i]] = true;
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(graph_backend(g));
        const std::size_t align = std::max<std::size_t>(ggml_backend_buft_get_alignment(buft), 16);
        std::vector<std::pair<ggml_tensor*, std::size_t>> placed;
        std::size_t total = 0;
        for (const Leaf& leaf : g->leaves)
        {
            ggml_tensor* t = leaf.tensor;
            if (leaf.role != LEAF_INPUT || !leaf.uploaded || leaf.host_only || t->buffer != nullptr || t->data != nullptr
                || t->view_src != nullptr || read.count(t) == 0)
                continue;
            if (std::any_of(g->causal_masks.begin(), g->causal_masks.end(), [t](const CausalMask& mask) { return mask.tensor == t; }))
                continue;
            total = (total + align - 1) / align * align;
            placed.emplace_back(t, total);
            total += ggml_backend_buft_get_alloc_size(buft, t);
        }
        if (placed.size() < 2) return;
        total = (total + align - 1) / align * align;
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, total);
        if (buf == nullptr) return;   // the allocator's memory, as before
        g->ephemeral.emplace_back(buf);
        char* base = static_cast<char*>(ggml_backend_buffer_get_base(buf));
        g->packed_span = ggml_new_tensor_1d(g->ctx, GGML_TYPE_I8, static_cast<std::int64_t>(total));
        if (g->packed_span == nullptr || ggml_backend_tensor_alloc(buf, g->packed_span, base) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("graph builder: binding the packed inputs failed");
        for (const auto& [t, offset] : placed)
        {
            if (ggml_backend_tensor_alloc(buf, t, base + offset) != GGML_STATUS_SUCCESS)
                throw std::runtime_error("graph builder: binding a packed input failed");
            g->packed[t] = offset;
        }
        ggml_backend_dev_t dev = ggml_backend_get_device(graph_backend(g));
        ggml_backend_buffer_type_t host = dev != nullptr ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
        ggml_backend_buffer_t stage = host != nullptr ? ggml_backend_buft_alloc_buffer(host, total) : nullptr;
        if (stage != nullptr)
        {
            g->ephemeral.emplace_back(stage);
            g->packed_stage = static_cast<std::uint8_t*>(ggml_backend_buffer_get_base(stage));
            std::memset(g->packed_stage, 0, total);
        }
        else
        {
            g->packed_stage_pageable.assign(total, 0);
            g->packed_stage = g->packed_stage_pageable.data();
        }
    }

#if defined(TSG_GGML_USE_CUDA)
    // Wide BF16 matmuls on NVIDIA already round their F32 activation to BF16 in cuBLAS lowering.
    // When several projections read the same rows, share that conversion in the graph allocator.
    void share_prefill_bf16_inputs(TsgGraph* g)
    {
        const char* option = std::getenv("TS_GGML_CUDA_SHARE_PREFILL_BF16_CAST");
        if (option == nullptr || std::strcmp(option, "1") != 0 || g->replayable || g->wide_token_products ||
            !g->host_moe.empty() || !g->tp_partials.empty() || tsg::multi_device_live() ||
            std::getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE") != nullptr || !tsg_dsv4_cuda_supports_native_bf16(graph_backend(g)))
            return;

        struct Products { ggml_tensor* first = nullptr; ggml_tensor* narrowed = nullptr; };
        std::unordered_map<ggml_tensor*, Products> inputs;
        for (ggml_tensor* node : g->nodes)
        {
            if (node == nullptr || node->op != GGML_OP_MUL_MAT || ggml_prec_get_acc(node) != GGML_PREC_UNDEFINED ||
                ggml_prec_get_src(node, 0) != GGML_PREC_UNDEFINED || ggml_prec_get_src(node, 1) != GGML_PREC_UNDEFINED ||
                ggml_get_op_params_i32(node, 1) != GGML_HINT_NONE)
                continue;
            ggml_tensor* w = node->src[0];
            ggml_tensor* x = node->src[1];
            if (w->type != GGML_TYPE_BF16 || x->type != GGML_TYPE_F32 || x->ne[1] < 128 ||
                w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
                !ggml_is_contiguous(w) || !ggml_is_contiguous(x))
                continue;

            auto& pair = inputs[x];
            if (pair.first == nullptr)
            {
                pair.first = node;
                continue;
            }
            if (pair.first == node) continue;
            if (pair.narrowed == nullptr)
            {
                auto* cast = ggml_cast(g->ctx, x, GGML_TYPE_BF16);
                if (!ggml_backend_supports_op(graph_backend(g), cast)) continue;
                pair.narrowed = cast;
                pair.first->src[1] = cast;
            }
            node->src[1] = pair.narrowed;
        }
    }
#endif

#if defined(TSG_GGML_USE_CUDA)
    // GraphProgram.GroupedRowProducts: the graph's products of the same few rows with matrices in the device's memory become views of one node
    // (TSG_GROUPED_PRODUCTS), and so does a product of rows that relu(limit tanh(x / limit))^2 makes for it alone, which the node takes along. True
    // where there were any: the graph's nodes are to be gathered again then.
    bool group_row_products(TsgGraph* g)
    {
        if (!g->grouped_row_products || g_backend_type != BACKEND_TYPE_CUDA || g->wide_token_products || g->dit_regions > 0 || g->fast_convs > 0
            || tsg::bonsai_any_transform() || !cuda_step_takes(CUDA_STEP_PRODUCTS))
            return false;
        struct Member { ggml_tensor *node, *weights; };
        struct Group { ggml_tensor* x; std::vector<Member> members; bool rounds = false; };
        // Rows written once: not a state's or a pause's, nor what an op in place writes. Two products that read those may stand on both sides of a write.
        const auto written_once = [g](const ggml_tensor* x) {
            while (x->op == GGML_OP_VIEW || x->op == GGML_OP_RESHAPE) x = x->src[0];
            if (x->op != GGML_OP_NONE) return x->view_src == nullptr;
            const Leaf* leaf = leaf_of(g, x);
            return leaf != nullptr && leaf->role == LEAF_INPUT;
        };
        std::vector<Group> groups;
        std::map<std::tuple<const ggml_tensor*, std::size_t, std::int64_t, std::int64_t>, std::size_t> group_of;   // by where the rows lie
        for (int i = 0; i < ggml_graph_n_nodes(g->graph); i++)
        {
            ggml_tensor* t = ggml_graph_node(g->graph, i);
            // A product as weight_product makes it: ggml's, a row-invariant step's (both of the same values here), or a float matrix's in its fixed order.
            const int kind = owned_kind(t);
            const bool plain = t->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(t, 1) == GGML_HINT_NONE && ggml_prec_get_acc(t) == GGML_PREC_UNDEFINED
                && ggml_prec_get_src(t, 0) == GGML_PREC_UNDEFINED && ggml_prec_get_src(t, 1) == GGML_PREC_UNDEFINED;
            const bool invariant = kind == tsg_rowinv_mmvq::product_kind, exact = kind == TSG_GRAPH_ROWS_PRODUCT;
            if (!plain && !invariant && !exact) continue;
            ggml_tensor *w = t->src[0], *x = invariant ? t->src[1]->src[0] : t->src[1];
            const std::int64_t rows = ggml_nelements(x) / std::max<std::int64_t>(1, x->ne[0]);
            if (rows < 1 || rows > tsg::kGroupedProductsMostRows || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !f32_aligned(x) || x->ne[0] != w->ne[0] || w->ne[2] != 1
                || w->ne[3] != 1 || w->nb[1] != ggml_row_size(w->type, w->ne[0]) || ggml_is_quantized(w->type) == exact || !resident_weight(g, w)
                || !tsg::cuda_grouped_products_take(graph_backend(g), w->type, w->ne[0], TSG_ROWS_PRODUCT_PART) || !written_once(x)
                || std::any_of(g->aliases.begin(), g->aliases.end(), [t](const TsgGraph::Alias& a) { return a.node == t; }))   // (placed inside a state)
                continue;
            const auto [at, first] = group_of.try_emplace({ x->view_src != nullptr ? x->view_src : x, x->view_src != nullptr ? x->view_offs : 0, x->ne[0], rows }, groups.size());
            if (first) groups.push_back({ x, {} });
            groups[at->second].members.push_back({ t, w });
            groups[at->second].rounds |= !exact;
        }
        std::unordered_map<const ggml_tensor*, std::pair<ggml_tensor*, std::size_t>> moved;   // each product, the node it is a view of now and where
        for (Group& group : groups)
        {
            std::vector<Member>& members = group.members;
            // Rows that nothing but these products reads, and that a bounded square makes.
            float limit = 0.0f;
            const std::size_t slot = ggml_hash_find(&g->graph->visited_hash_set, group.x);
            ggml_tensor* bounded = std::all_of(members.begin(), members.end(), [&](const Member& m) { return owned_kind(m.node) != TSG_GRAPH_ROWS_PRODUCT && m.node->op == GGML_OP_MUL_MAT; })
                    && g->graph->use_counts[slot] == static_cast<int>(members.size()) && members.front().node->src[1] == group.x
                ? clamped_squared_relu_of(group.x, limit) : nullptr;
            if (bounded != nullptr && (!ggml_is_contiguous(bounded) || !f32_aligned(bounded)
                    || std::any_of(g->outputs.begin(), g->outputs.end(), [&](const Output& o) { return o.tensor == group.x || o.tensor->view_src == group.x; })))
                bounded = nullptr;
            if (!group.rounds || (members.size() < 2 && bounded == nullptr)) continue;
            // The matrices of many rows first: the launch ends with blocks of the short ones.
            std::stable_sort(members.begin(), members.end(), [](const Member& a, const Member& b) { return a.weights->ne[1] > b.weights->ne[1]; });
            for (std::size_t from = 0; from < members.size(); from += tsg_grouped_products::kMost)
            {
                const std::size_t count = std::min<std::size_t>(tsg_grouped_products::kMost, members.size() - from);
                if (count == 1 && bounded == nullptr) break;
                tsg_grouped_products& of = g->grouped_products.emplace_back();
                of.inputs = group.x->ne[0];
                of.rows = ggml_nelements(group.x) / of.inputs;
                of.count = static_cast<int>(count);
                of.part = TSG_ROWS_PRODUCT_PART;
                of.limit = bounded != nullptr ? limit : 0.0f;
                std::vector<ggml_tensor*> operands{ bounded != nullptr ? bounded : group.x };
                for (std::size_t i = 0; i < count; i++)
                {
                    ggml_tensor* w = members[from + i].weights;
                    of.at[i] = of.floats;
                    of.floats += GGML_PAD(w->ne[1] * of.rows, 32);   // as aligned as a node of its own
                    operands.push_back(w);
                }
                const std::int64_t work = static_cast<std::int64_t>((tsg::cuda_grouped_products_work(of.inputs, of.rows) + sizeof(float) - 1) / sizeof(float));
                ggml_tensor* node = owned_node(g, TSG_GROUPED_PRODUCTS, of.floats + work, 1, 1, 1, operands, 0, "products of the same rows");
                g->owned_descs.back().object = &of;
                g->owned_descs.back().cuda_compute = tsg::cuda_grouped_products_run;
                for (std::size_t i = 0; i < count; i++) moved[members[from + i].node] = { node, static_cast<std::size_t>(of.at[i]) * sizeof(float) };
                g_grouped_products.fetch_add(static_cast<std::int64_t>(count), std::memory_order_relaxed);
            }
        }
        if (moved.empty()) return false;
        // Each product a view of its node, and whatever was a view of the product.
        for (ggml_tensor* t = ggml_get_first_tensor(g->ctx); t != nullptr; t = ggml_get_next_tensor(g->ctx, t))
        {
            if (const auto it = t->view_src != nullptr ? moved.find(t->view_src) : moved.end(); it != moved.end())
            {
                t->view_src = it->second.first;
                t->view_offs += it->second.second;
            }
            const auto it = moved.find(t);
            if (it == moved.end()) continue;
            const auto [node, offset] = it->second;
            if (t->op == GGML_OP_CUSTOM && owned_kind(t) == TSG_GRAPH_ROWS_PRODUCT)
            {
                // (Its node had room for the parts' sums behind the product.)
                t->ne[0] = t->src[0]->ne[1] * (ggml_nelements(t->src[1]) / t->src[1]->ne[0]);
                t->nb[1] = t->nb[2] = t->nb[3] = static_cast<std::size_t>(t->ne[0]) * sizeof(float);
            }
            t->op = GGML_OP_VIEW;
            std::memset(t->op_params, 0, sizeof(t->op_params));
            std::memcpy(t->op_params, &offset, sizeof(offset));
            std::fill(std::begin(t->src), std::end(t->src), nullptr);
            t->src[0] = t->view_src = node;
            t->view_offs = offset;
        }
        return true;
    }
#endif

    // The results of the served regions whose nodes write a state: they run whoever reads what they compute, as an effect of the
    // program's does. A prompt step that hands the host nothing reads no output of its last layer: Inkling 2's short convolution there
    // stayed out of the graph on ggml_cuda and kept the window of the step before. A region with an effect of its own needs none of
    // this, and its results may well be unread: a prompt's delta-net outputs on ggml_metal are, where a product takes their halves.
    template <typename Visit>
    void visit_state_writers(const TsgGraph* g, const Visit& visit)
    {
        for (const ServedRegion& region : g->regions)
            if (region.writes && !region.placed)
                for (ggml_tensor* result : region.results) visit(result);
    }

    // Host-expert pauses whose result nothing reads: a step's last MoE layer when no output reads the stream past it (a prompt
    // piece that is not its request's last, whose head the program leaves out; a piece before a row replay's start, which runs
    // the later layers over one kept row for their caches). ggml leaves the device nodes only such a layer's result reaches out
    // of the graph, but build() expanded every pause's boundary tensors in program order, so the seam ran anyway: every route
    // on the host (its tier part, unreached, was not in the graph: "the tier part is not in the step's graph"), uploaded into
    // rows no node read, after the device nodes that feed the pause alone (the layer's router, the stream into its FFN).
    // Qwen3.8 Flash Next's layer 47 did so over the first 4,096 rows of every longer prompt, DeepSeek V4.1's layer 39 over
    // YOCO's cut pieces; on ggml_metal a piece of up to 8 rows failed its step, its event seams enqueuing the unplaced tier
    // part for tsm ("tsm: an unbound tensor"). Such pauses are dropped here. Going backwards over them, a pause stays when an
    // output, an effect, a state alias or a pause that stays reaches its result (what the expansions below reach), with its
    // overlap cut. Not under tensor parallelism (every rank's seam is a summed partial, reduced whether read or not), nor where no
    // pause would remain (the run keeps the graph's segmented path, which a ranked run decided before the build). Returns the
    // pauses dropped (tsg::host_moe_seam_count(1) counts them too).
    int drop_unread_host_moe(TsgGraph* g)
    {
        if (g->host_moe.empty() || !g->tp_partials.empty()) return 0;
        std::unordered_set<const ggml_tensor*> reached;
        std::vector<const ggml_tensor*> stack;
        auto reach = [&](const ggml_tensor* t) {
            if (t == nullptr || !reached.insert(t).second) return;
            stack.push_back(t);
            while (!stack.empty())
            {
                const ggml_tensor* node = stack.back();
                stack.pop_back();
                for (const ggml_tensor* src : node->src)
                    if (src != nullptr && reached.insert(src).second) stack.push_back(src);
                if (node->view_src != nullptr && reached.insert(node->view_src).second) stack.push_back(node->view_src);
            }
        };
#if defined(TSG_GGML_USE_CUDA)
        for (const auto& batch : g->gdn_batches)
            for (int s = 0; s < batch.n; s++) reach(batch.leaf[s]);
#endif
#if defined(TSG_GGML_USE_METAL)
        for (const auto& step : g->metal_gdn_steps) visit_gdn_step(step, [&](ggml_tensor* t) { reach(t); });
#endif
        for (const auto& step : g->delta_products) visit_delta_product(step, [&](ggml_tensor* t) { reach(t); });
        for (ggml_tensor* t : g->effects) reach(t);
        visit_state_writers(g, reach);
        for (const Output& o : g->outputs) reach(o.tensor);
        for (const GreedyHead& h : g->greedy) { reach(h.values); reach(h.sums); }
        for (const auto& a : g->aliases) { reach(a.node); reach(a.fallback); }
        const std::size_t n = g->host_moe.size();
        std::vector<char> keep(n, 1);
        int dropped = 0;
        for (std::size_t k = n; k-- > 0;)
        {
            const tsg::HostMoeSegment& hm = g->host_moe[k];
            if (hm.io_wait) continue;   // an overlap cut goes with its pause
            const bool read = hm.result == nullptr || reached.count(hm.result) != 0;
            if (k + 1 < n && g->host_moe[k + 1].io_wait) keep[k + 1] = read;
            if (!read)
            {
                keep[k] = 0;
                ++dropped;
                continue;
            }
            const auto& [keep_logits, hold_ids] = g->host_moe_holds[k];
            for (const ggml_tensor* t : { hm.moe_in, hm.weights, hm.up_scales, keep_logits, hm.sel_ids, hold_ids,
                                          hm.pred_next })
                reach(t);
            for (const ggml_tensor* view : hm.hot_scale_views) reach(view);
        }
        if (dropped == 0 || std::count(keep.begin(), keep.end(), 1) == 0) return 0;
        std::vector<int> index(n, -1);
        std::vector<tsg::HostMoeSegment> kept_moe;
        std::vector<std::pair<ggml_tensor*, ggml_tensor*>> kept_holds;
        for (std::size_t k = 0; k < n; ++k)
        {
            if (!keep[k])
            {
                static std::atomic<bool> s_noted{false};
                const tsg::HostMoeSegment& hm = g->host_moe[k];
                if (!hm.io_wait && !s_noted.exchange(true, std::memory_order_relaxed))
                    std::fprintf(stderr, "[host-moe] graph builder: layer %d (%d rows): nothing reads the layer's result; "
                        "its host-expert pause is dropped (noted once)\n", hm.layer, hm.seq_len);
                continue;
            }
            // The read-ahead guesses the next pause's misses: none to read for one dropped.
            if (k + 1 < n && !keep[k + 1]) g->host_moe[k].pred_next = nullptr;
            index[k] = static_cast<int>(kept_moe.size());
            kept_moe.push_back(std::move(g->host_moe[k]));
            kept_holds.push_back(g->host_moe_holds[k]);
        }
        g->host_moe = std::move(kept_moe);
        g->host_moe_holds = std::move(kept_holds);
        std::vector<std::pair<int, int>> order;
        order.reserve(g->order.size());
        for (const auto& [kind, i] : g->order)
            if (kind != 1) order.emplace_back(kind, i);
            else if (index[static_cast<std::size_t>(i)] >= 0) order.emplace_back(kind, index[static_cast<std::size_t>(i)]);
        g->order = std::move(order);
        for (int i = 0; i < dropped; ++i) tsg::host_moe_seam_count(1);
        return dropped;
    }

    // Moves each INT4 product up behind the last one before it that reads the same tokens (a layer's query, key, value and
    // output gate), so that they share one rounding of those tokens (ggml_cuda: one launch). The tokens are its only operand,
    // so nothing between the two is one of it; a product with a second one (a SwiGLU's) stays where it is.
    void gather_products_of_one_input(ggml_cgraph* graph)
    {
        std::unordered_map<const ggml_tensor*, int> last;   // the tokens -> the position of the last product that reads them
        for (int i = 0; i < graph->n_nodes; i++)
        {
            ggml_tensor* node = graph->nodes[i];
            if (owned_kind(node) != TSG_GRAPH_INT4_PRODUCT || node->src[1] != nullptr) continue;
            auto [it, first] = last.try_emplace(node->src[0], i);
            if (first) continue;
            const int to = it->second + 1;
            std::rotate(graph->nodes + to, graph->nodes + i, graph->nodes + i + 1);
            for (auto& entry : last)
                if (entry.second >= to && entry.first != node->src[0]) entry.second++;
            it->second = to;
        }
    }

#if defined(TSG_GGML_USE_METAL)
    // Calls visit(tensor, written) for every tensor one of the nodes of several sequences reaches through its object
    // (tsg_metal_gdn_step.h, tsg_metal_decode_attn.h) instead of a source; false for any other node.
    template <typename Visit>
    bool visit_sequence_memory(const ggml_tensor* node, const Visit& visit)
    {
        const int kind = owned_kind(node);
        const void* object = kind != 0 ? static_cast<const tsg_dsv4_fused_desc*>(
            reinterpret_cast<const ggml_custom_op_params*>(node->op_params)->userdata)->object : nullptr;
        if (kind >= TSG_METAL_GDN_ROWS && kind <= TSG_METAL_GDN_WINDOWS)
        {
            for (const tsg_metal_gdn_layer& l : static_cast<const tsg_metal_gdn_step*>(object)->layers)
            {
                visit(l.window.leaf, kind == TSG_METAL_GDN_ROWS);
                visit(l.state.leaf, kind == TSG_METAL_GDN_ROWS);
                if (l.saved.leaf != nullptr) visit(l.saved.leaf, true);
                if (l.history.leaf != nullptr) visit(l.history.leaf, true);
            }
        }
        else if (kind == TSG_DELTA_PRODUCT || kind == TSG_DELTA_PRODUCT_COMMIT)
        {
            const bool commit = kind == TSG_DELTA_PRODUCT_COMMIT;
            for (const tsg_delta_product_sequence& q : static_cast<const tsg_delta_product*>(object)->sequences)
            {
                visit(q.window.leaf, commit || !q.is_window());
                visit(q.state.leaf, commit || !q.is_window());
                if (q.is_window()) visit(q.saved.leaf, !commit);
                if (q.is_window()) visit(q.history.leaf, !commit);
                if (q.follows != nullptr) visit(q.follows, false);
            }
        }
        else if (kind == TSG_METAL_DECODE_ATTENTION)
        {
            const auto& b = *static_cast<const tsg_decode_attn_batch*>(object);
            for (int i = 0; i < b.n; i++)
                for (const ggml_tensor* t : { b.lane[i].k, b.lane[i].v, b.lane[i].mask }) visit(t, false);
        }
        else if (kind == TSG_METAL_DECODE_KV_STORE)
        {
            const auto& b = *static_cast<const tsg_decode_kv_batch*>(object);
            for (int i = 0; i < b.n; i++)
            {
                visit(b.lane[i].k, true);
                visit(b.lane[i].v, true);
                visit(b.lane[i].cell, false);
            }
        }
        else if (kind == TSG_METAL_DECODE_ROW_WRITES || kind == TSG_METAL_DECODE_ROW_READS)
        {
            const auto& b = *static_cast<const tsg_decode_row_batch*>(object);
            for (int i = 0; i < b.n; i++)
            {
                visit(b.lane[i].cache, kind == TSG_METAL_DECODE_ROW_WRITES);
                visit(b.lane[i].cells, false);
            }
        }
        else if (kind == TSG_METAL_STEP_ATTENTION || kind == TSG_METAL_STEP_KEYS)
        {
            const auto& a = *static_cast<const tsg_metal_step_attn*>(object);
            for (const auto& l : a.lanes)
            {
                visit(l.k, true);
                visit(l.v, true);
                visit(l.cells, false);
                if (l.index != nullptr) visit(l.index, false);
            }
            if (a.spans != nullptr) visit(a.spans, false);
        }
        else if (kind == TSG_METAL_STEP_INDEX_KEYS)
            for (const auto& l : static_cast<const tsg_metal_step_index*>(object)->lanes)
            {
                visit(l.cache, true);
                visit(l.cells, false);
                if (l.positions != nullptr) visit(l.positions, false);
            }
        else if (kind == TSG_GRAPH_STEP_NGRAM)
            for (const auto& q : static_cast<const tsg::MetalStepNgram*>(object)->sequences) visit(q.past, true);
        else return false;
        return true;
    }

    // While one lives, a node that reads or writes what an earlier node of several sequences writes, or writes what it reads,
    // names that node as a source. ggml's optimizer sees what a node touches by its sources and result alone, and moves a node
    // ahead of those it shares nothing with: a product over a cache went ahead of the store of the step's own row there.
    class SequenceNodeOrder
    {
    public:
        explicit SequenceNodeOrder(TsgGraph* g)
        {
            if (g->metal_gdn_steps.empty() && g->delta_products.empty() && g->metal_attn_batches.empty() && g->metal_kv_batches.empty() && g->metal_row_batches.empty()
                && g->metal_step_attns.empty() && g->metal_step_indexes.empty() && g->metal_ngram_layers.empty())
                return;
            struct Last { ggml_tensor* node; int at; };
            std::unordered_map<const ggml_tensor*, Last> writers, readers;   // of a tensor's memory, among the nodes so far
            auto memory = [](const ggml_tensor* t) { return t->view_src != nullptr ? t->view_src : t; };
            for (int i = 0; i < ggml_graph_n_nodes(g->graph); i++)
            {
                ggml_tensor* node = ggml_graph_node(g->graph, i);
                if (visit_sequence_memory(node, [&](const ggml_tensor* t, bool written) { (written ? writers : readers)[memory(t)] = { node, i }; }))
                    continue;
                // The optimizer moves no custom node, and a view touches no memory.
                if (node->op == GGML_OP_CUSTOM || ggml_op_is_empty(node->op) || node->src[kSlot] != nullptr) continue;
                Last last{ nullptr, -1 };
                auto behind = [&](const std::unordered_map<const ggml_tensor*, Last>& nodes, const ggml_tensor* t) {
                    const auto it = nodes.find(memory(t));
                    if (it != nodes.end() && it->second.at > last.at) last = it->second;
                };
                for (const ggml_tensor* src : node->src)
                    if (src != nullptr) behind(writers, src);
                behind(writers, node);
                behind(readers, node);
                if (last.node == nullptr) continue;
                node->src[kSlot] = last.node;   // the last of them suffices: they keep their own order
                ordered_.push_back(node);
            }
        }
        ~SequenceNodeOrder()
        {
            for (ggml_tensor* node : ordered_) node->src[kSlot] = nullptr;
        }
        SequenceNodeOrder(const SequenceNodeOrder&) = delete;
        SequenceNodeOrder& operator=(const SequenceNodeOrder&) = delete;

    private:
        static constexpr int kSlot = GGML_MAX_SRC - 1;
        std::vector<ggml_tensor*> ordered_;
    };
#endif

#if defined(TSG_GGML_USE_METAL)
    // What the program, or a pause in it, reads of the nodes' results beside the operands of the graph's nodes.
    template <class Reads>
    void visit_other_readers(TsgGraph* g, const Reads& reads)
    {
        for (const Output& o : g->outputs) reads(o.tensor);
        for (const ggml_tensor* t : g->effects) reads(t);
        for (const tsg::HostMoeSegment& hm : g->host_moe) for (const ggml_tensor* t : { hm.moe_in, hm.weights, hm.sel_ids, hm.up_scales, hm.pred_next }) reads(t);
        for (const auto& step : g->metal_gdn_steps) visit_gdn_step(step, [&](ggml_tensor* t) { reads(t); });
    }

    bool is_view(const ggml_tensor* node)
    {
        return node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE;
    }

    // A hyper-connection's node leaves of its rows what something reads: the floats of a read's mix or of a write's streams beside the halves that other
    // nodes take (half_rows_beside, hc_leave_halves), or a write's halves.
    void drop_unread_hc_rows(TsgGraph* g)
    {
        std::unordered_map<ggml_tensor*, int> read;   // of each node that leaves both, what is read
        for (int i = 0; i < ggml_graph_n_nodes(g->graph); i++)
            if (ggml_tensor* node = ggml_graph_node(g->graph, i); (owned_kind(node) == TSG_GRAPH_STEP_HC_READ || owned_kind(node) == TSG_GRAPH_STEP_HC_WRITE)
                && (owned_desc(node)->i4 & tsg::METAL_STEP_HC_HALVES) != 0)
                read[node] = owned_kind(node) == TSG_GRAPH_STEP_HC_READ ? tsg::METAL_STEP_HC_HALVES : 0;
        if (read.empty()) return;
        const auto reads = [&](const ggml_tensor* t) {
            if (t == nullptr || t->type != GGML_TYPE_F32) return;
            const auto it = read.find(const_cast<ggml_tensor*>(t->view_src != nullptr ? t->view_src : t));
            if (it != read.end() && t->view_offs < it->first->nb[1] * static_cast<std::size_t>(owned_desc(it->first)->i5)) it->second |= tsg::METAL_STEP_HC_FLOATS;
        };
        for (int i = 0; i < ggml_graph_n_nodes(g->graph); i++)
        {
            const ggml_tensor* node = ggml_graph_node(g->graph, i);
            if (is_view(node)) continue;
            const bool given = (owned_kind(node) == TSG_GRAPH_STEP_HC_READ || owned_kind(node) == TSG_GRAPH_STEP_HC_WRITE) && owned_desc(node)->i3 == 2;
            if (given) read.at(node->src[0]) |= tsg::METAL_STEP_HC_HALVES;
            for (int k = given ? 1 : 0; k < GGML_MAX_SRC; k++) reads(node->src[k]);
        }
        visit_other_readers(g, reads);
        for (const auto& [node, leaves] : read)
        {
            tsg_dsv4_fused_desc& d = *owned_desc(node);
            d.i4 = leaves != 0 ? leaves : tsg::METAL_STEP_HC_FLOATS;
            if (d.kind == TSG_GRAPH_STEP_HC_WRITE) set_rows(node, tsg::metal_step_hc_write_rows(hc_write_shape(d)));   // (a read's results lie behind its floats)
        }
    }

    // The same for the reads of residual streams (wide_half_rows).
    void drop_unread_wide_rows(TsgGraph* g)
    {
        std::unordered_map<const ggml_tensor*, unsigned> read;   // of each node, the reads whose floats something takes
        for (int i = 0; i < ggml_graph_n_nodes(g->graph); i++)
            if (const ggml_tensor* node = ggml_graph_node(g->graph, i); owned_kind(node) == TSG_WIDE_RESIDUAL) read[node] = 0;
        if (read.empty()) return;
        const auto reads = [&](const ggml_tensor* t) {
            const auto it = t != nullptr && t->type == GGML_TYPE_F32 && t->view_src != nullptr ? read.find(t->view_src) : read.end();
            if (it == read.end()) return;
            const tsg_wide_residual& w = *static_cast<const tsg_wide_residual*>(owned_desc(it->first)->object);
            const std::size_t from = t->view_offs, to = from + ggml_nbytes(t);
            for (int i = 0; i < 2; i++)
                if (from < w.halves_at(i) && to > w.read_at(i)) it->second |= 1u << i;
        };
        for (int i = 0; i < ggml_graph_n_nodes(g->graph); i++)
        {
            const ggml_tensor* node = ggml_graph_node(g->graph, i);
            if (is_view(node)) continue;
            for (const ggml_tensor* t : node->src) reads(t);
        }
        visit_other_readers(g, reads);
        for (const auto& [node, floats] : read)
        {
            tsg_wide_residual& w = *static_cast<tsg_wide_residual*>(owned_desc(node)->object);
            w.floats = w.halves == 0 ? w.floats : w.floats & (floats | ~w.halves);
        }
    }
#endif

    // Device copies made while a graph's leaves are bound, of states that hold zeros so far (ggml_metal: zero_fresh_states). They are
    // the cache's already, which takes them for written: whatever ends the binding early, they get their zeros first.
    struct FreshStates
    {
        std::vector<ggml_tensor*> tensors;
        std::vector<HostRange> ranges;
        void zero()   // by the host
        {
            for (ggml_tensor* t : tensors) ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
            tensors.clear();
        }
        ~FreshStates() { zero(); }
    };

    // Bind a weight or state leaf to memory that outlives the run: its cached device copy, uploaded where it is new, or its host
    // bytes where the device reads them. False: neither takes it, and it lives in compute memory. `fresh_weights`: a leaf got a
    // new device copy.
    bool bind_leaf(TsgGraph* g, ggml_backend_dev_t dev, const Leaf& leaf, FreshStates& fresh, bool& fresh_weights)
    {
        // Weights live as long as the model, so even a small one (a norm, a per-head gate
        // constant) keeps a device copy: in compute memory it would be uploaded every run, a
        // synchronous copy per tensor on CUDA (~180 per Qwen3.8-27B decode step).
        if (leaf.bytes < tsg::kLeastStateDeviceCopyBytes && leaf.role != LEAF_WEIGHT) return false;
        const auto usage = leaf.role == LEAF_STATE ? GGML_BACKEND_BUFFER_USAGE_COMPUTE : GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
        bool needs_upload = false;
        if (try_bind_cached_tensor(g_backend, dev, leaf.tensor, leaf.data, leaf.bytes, needs_upload, usage))
        {
            // The verify result's used prefix is filled in place, then read by the commit.
            // A new device binding for this scratch does not need its host contents.
            if (needs_upload && !(leaf.overwritten && g_backend_type == BACKEND_TYPE_CUDA))
            {
                // An overlapped step still running may read the device copy this rewrites (TSGgml_GraphOverlapSteps).
                host_read_barrier();
                const void* source = resolve_upload_source(leaf.data);
                // A state nothing has written yet, a new slot's cache: its zeros are made on the device.
                if (leaf.role == LEAF_STATE && leaf.bytes >= 64 * 1024 && never_written(source, leaf.bytes))
                {
                    if (g_backend_type == BACKEND_TYPE_METAL)
                    {
                        fresh.tensors.push_back(leaf.tensor);
                        fresh.ranges.push_back({ leaf.data, leaf.bytes });
                    }
                    else
                        ggml_backend_tensor_memset(leaf.tensor, 0, 0, leaf.bytes);
                }
                else
                    ggml_backend_tensor_set(leaf.tensor, source, 0, leaf.bytes);
            }
            fresh_weights |= needs_upload && leaf.bytes >= 4096;
            return true;
        }
        ggml_backend_buffer_t buf = nullptr;
        return leaf.bytes >= 4096 && try_get_host_ptr_buffer(g_backend, dev, leaf.data, leaf.bytes, true, buf)
            && ggml_backend_tensor_alloc(buf, leaf.tensor, leaf.data) == GGML_STATUS_SUCCESS;
    }

    // The zeros of the states bind_leaf left to the device.
    void zero_fresh_states(TsgGraph* g, FreshStates& fresh)
    {
#if defined(TSG_GGML_USE_METAL)
        if (fresh.tensors.empty()) return;
        // The device makes the zeros while the host allocates and encodes the graph, which runs behind them. (ggml-metal's
        // memset is the host's, 2.6 ms for the 87 MB of a slot of Qwen4-35B-A3B on an M5 Pro; the device takes 0.7.)
        if (tsg::metal_stream_zero(graph_backend(g), fresh.tensors.data(), static_cast<int>(fresh.tensors.size())))
        {
            fresh.tensors.clear();
            mark_pending_device_work(fresh.ranges);
            return;
        }
#else
        (void) g;
#endif
        fresh.zero();
    }

    // A graph that replays keeps every node and binding until it is bound to other states: a stable non-zero id
    // lets ggml-cuda reuse its captured CUDA graph without re-comparing every node per run (it
    // treats id 0 as unknown). One-shot graphs keep 0.
    std::uint64_t next_replay_uid()
    {
        static std::atomic<std::uint64_t> next_uid{UINT64_C(0x5453475200000000)};   // "TSGR"
        return next_uid.fetch_add(1, std::memory_order_relaxed);
    }

    // The states of a built graph that replays, moved to other host memory (`data`, in the order of the program's state leaves):
    // the same program over another request's caches. Every binding of the graph is a tensor's buffer and address, read anew by
    // each run (ggml-metal's and TensorSharp's encoders, ggml-cpu's kernels), so it is the leaves, the results aliased into them
    // and the views of both that move; the nodes, their order and the compute memory stay. ggml-cuda keeps recordings of a
    // graph's launches and is refused. False, with the graph as it was, where a state cannot be bound.
    bool rebind_states(TsgGraph* g, void* const* data, const std::int64_t* bytes, int n)
    {
        if (!g->built || !g->replayable || g->galloc == nullptr) { set_last_error("graph builder: only a built graph that replays moves to other states."); return false; }
        if (g_backend_type != BACKEND_TYPE_METAL && g_backend_type != BACKEND_TYPE_CPU)
        {
            set_last_error("graph builder: this backend's graphs stay with the states they were built over.");
            return false;
        }
        std::vector<Leaf*> states;
        for (Leaf& leaf : g->leaves)
            if (leaf.role == LEAF_STATE) states.push_back(&leaf);
        if (static_cast<int>(states.size()) != n) { set_last_error("graph builder: another number of states."); return false; }
        // A device copy of another size than the leaf's would be made anew, from host bytes that may be behind it.
        const auto copied_otherwise = [](void* state, std::size_t size)
        {
            std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
            const auto copy = g_host_buffer_cache.find(state);
            return copy != g_host_buffer_cache.end() && copy->second.mode == CachedBufferMode::DeviceCopy && copy->second.bytes != size;
        };
        // Which states are one memory is part of the program (same_state: lanes over one cache are served apart).
        std::unordered_map<const void*, const void*> to, from;
        for (int i = 0; i < n; i++)
        {
            const Leaf& leaf = *states[static_cast<std::size_t>(i)];
            if (data[i] == nullptr || static_cast<std::size_t>(bytes[i]) < leaf.bytes || leaf.host_only || copied_otherwise(data[i], leaf.bytes))
            {
                set_last_error("graph builder: a state is of another size than the one it replaces.");
                return false;
            }
            if (to.emplace(leaf.data, data[i]).first->second != data[i] || from.emplace(data[i], leaf.data).first->second != leaf.data)
            {
                set_last_error("graph builder: the states share memory otherwise than the graph's.");
                return false;
            }
        }
        struct Bound { void* data; ggml_backend_buffer_t buffer; void* address; };
        std::vector<Bound> before;
        before.reserve(states.size());
        for (const Leaf* leaf : states) before.push_back({ leaf->data, leaf->tensor->buffer, leaf->tensor->data });
        const auto as_it_was = [&]()
        {
            for (std::size_t i = 0; i < states.size(); i++)
            {
                states[i]->data = before[i].data;
                states[i]->tensor->buffer = before[i].buffer;
                states[i]->tensor->data = before[i].address;
            }
        };
        ggml_backend_dev_t dev = ggml_backend_get_device(graph_backend(g));
        FreshStates fresh;
        bool fresh_weights = false, bound = true;
        try
        {
            for (int i = 0; i < n && bound; i++)
            {
                Leaf& leaf = *states[static_cast<std::size_t>(i)];
                leaf.data = data[i];
                if (leaf.uploaded) continue;   // in compute memory (or read by nothing): each run uploads it from its host bytes
                leaf.tensor->buffer = nullptr;
                leaf.tensor->data = nullptr;
                bound = bind_leaf(g, dev, leaf, fresh, fresh_weights);
            }
            zero_fresh_states(g, fresh);   // the copies made stay cached for the next graph, bound here or not
        }
        catch (...)
        {
            fresh.zero();   // while the leaves are still on them
            as_it_was();
            throw;
        }
        if (!bound)
        {
            as_it_was();
            set_last_error("graph builder: a state could not be bound.");
            return false;
        }
        if (!g->state_views_listed)
        {
            std::unordered_set<const ggml_tensor*> roots;
            for (const Leaf* leaf : states)
                if (!leaf->uploaded) roots.insert(leaf->tensor);
            for (const auto& a : g->aliases)
                if (a.resident) roots.insert(a.node);
            for (ggml_tensor* t = ggml_get_first_tensor(g->ctx); t != nullptr; t = ggml_get_next_tensor(g->ctx, t))
                if (t->view_src != nullptr && t->buffer != nullptr && roots.count(t->view_src) != 0) g->state_views.push_back(t);
            g->state_views_listed = true;
        }
        for (const auto& a : g->aliases)
        {
            if (!a.resident) continue;
            a.node->buffer = a.base->buffer;
            a.node->data = static_cast<char*>(a.base->data) + a.offset;
        }
        for (ggml_tensor* view : g->state_views)
        {
            view->buffer = view->view_src->buffer;
            view->data = static_cast<char*>(view->view_src->data) + view->view_offs;
        }
        g->graph->uid = next_replay_uid();
        return true;
    }

    bool build(TsgGraph* g)
    {
        drop_unread_host_moe(g);
#if defined(TSG_GGML_USE_CUDA)
        if (g->uses_cuda_byte_lookup && (!g->host_moe.empty() || !g->tp_partials.empty()
                || g->dit_regions != 0 || g->wide_token_products || g->fast_convs != 0))
        {
            set_last_error("graph builder: CUDA ByteLookup requires the single-device fused graph runner.");
            return false;
        }
#endif
        g->graph = ggml_new_graph_custom(g->ctx, graph_slots(g->max_nodes), false);
        if (g->graph == nullptr) { set_last_error("graph builder: graph allocation failed."); return false; }
        if (g->serving >= 0 || !g->open_regions.empty()) { set_last_error("graph builder: a fused region is still open."); return false; }
#if defined(TSG_GGML_USE_CUDA)
        if (!g->shared_expert_forks.empty()) { set_last_error("graph builder: a shared expert fork has no join."); return false; }
        lower_hc_up_gemvs(g);
        share_prefill_bf16_inputs(g);
#endif
        const auto gather = [&]() {
#if defined(TSG_GGML_USE_CUDA)
            // The batched recurrent kernels reference their histories through descriptors. Keep those
            // leaves live even when no ordinary graph operand needs them. The graph allocator then
            // places small histories and histories whose persistent device allocation was declined.
            for (const auto& batch : g->gdn_batches)
                for (int s = 0; s < batch.n; s++) ggml_build_forward_expand(g->graph, batch.leaf[s]);
#endif
#if defined(TSG_GGML_USE_METAL)
            // The same for ggml_metal's delta-net nodes (try_serve_gdn_step_metal).
            for (const auto& step : g->metal_gdn_steps) visit_gdn_step(step, [&](ggml_tensor* t) { ggml_build_forward_expand(g->graph, t); });
#endif
            for (const auto& step : g->delta_products) visit_delta_product(step, [&](ggml_tensor* t) { ggml_build_forward_expand(g->graph, t); });
            // Effects and host-expert pauses in program order: a pause's boundary tensors come before any node that
            // reads its result (moe_out has no producer, so nothing else orders them).
            for (const auto& [kind, index] : g->order)
            {
                if (kind == 0)
                {
                    ggml_build_forward_expand(g->graph, g->effects[static_cast<std::size_t>(index)]);
                    continue;
                }
                const tsg::HostMoeSegment& hm = g->host_moe[static_cast<std::size_t>(index)];
                const auto& [keep_logits, hold_ids] = g->host_moe_holds[static_cast<std::size_t>(index)];
                ggml_build_forward_expand(g->graph, hm.moe_in);
                // The route weights before the ids: their parents then come in llama.cpp's order (softmax, reshape,
                // argsort, view, get_rows, ...), the node sequence ggml-metal's top-k MoE fusion matches.
                ggml_build_forward_expand(g->graph, hm.weights);
                if (hm.up_scales != nullptr) ggml_build_forward_expand(g->graph, hm.up_scales);
                if (keep_logits != nullptr) ggml_build_forward_expand(g->graph, keep_logits);
                ggml_build_forward_expand(g->graph, hm.sel_ids);
                if (hold_ids != nullptr) ggml_build_forward_expand(g->graph, hold_ids);
                if (hm.pred_next != nullptr) ggml_build_forward_expand(g->graph, hm.pred_next);   // read at this pause
                // Expand the views of the packed tier scale table before its matrix products. The CUDA expert fusion
                // matches the resulting consecutive matmul, reshape, repeat, get_rows and multiply nodes.
                for (ggml_tensor* view : hm.hot_scale_views)
                    if (view != nullptr) ggml_build_forward_expand(g->graph, view);
            }
            for (const Output& o : g->outputs) ggml_build_forward_expand(g->graph, o.tensor);
            // A greedy head's candidates and sums (its output reads them, not the node the program reads).
            for (const GreedyHead& h : g->greedy)
            {
                ggml_build_forward_expand(g->graph, h.values);
                ggml_build_forward_expand(g->graph, h.sums);
            }
            // Every tensor-parallel partial is computed and reduced on every rank, read or not: a rank that does not run the
            // head never reads its last block's sum, yet the other ranks' reduce needs its partial (and the ranks must cut
            // their graphs at the same boundaries).
            for (ggml_tensor* t : g->tp_partials) ggml_build_forward_expand(g->graph, t);
            // A state writer that nothing above reached. One that something reads is in the graph where its reader put it, without
            // its results' views, which would hold its memory to the end of the graph.
            visit_state_writers(g, [&](ggml_tensor* result) {
                const ggml_tensor* node = result->view_src != nullptr ? result->view_src : result;
                if (!ggml_hash_contains(&g->graph->visited_hash_set, const_cast<ggml_tensor*>(node))) ggml_build_forward_expand(g->graph, result);
            });
        };
        gather();
#if defined(TSG_GGML_USE_CUDA)
        if (group_row_products(g))
        {
            ggml_graph_clear(g->graph);
            gather();
        }
#endif
#if defined(TSG_GGML_USE_METAL)
        drop_unread_hc_rows(g);
        drop_unread_wide_rows(g);
#endif
        // 8-bit activations for the products of the FP4 types the program names (NVFP4 and MXFP4 for the model's
        // --nvfp4-prompt-activations q8 and for the shared decoder's decode-size steps): ggml's per-op request, which
        // ggml-cuda's product kernels honour on Blackwell instead of their native NVFP4 or MXFP4 activations (mmq.cu,
        // ggml_cuda_mmq_get_prec_src1, and the fused gate/up product reads it from both of its products). Every other route
        // quantizes them to 8 bits anyway. A view of a weight keeps its type, so a row block of one is found too.
        if (g->q8_fp4_activations != 0)
            for (int i = 0; i < ggml_graph_n_nodes(g->graph); i++)
            {
                ggml_tensor* node = ggml_graph_node(g->graph, i);
                if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && node->src[0] != nullptr
                    && (g->q8_fp4_activations & fp4_activation_bit(node->src[0]->type)) != 0
                    && !ggml_prec_set_src(node, GGML_PREC_Q8, 1))
                    throw std::runtime_error("graph builder: an FP4 product refused the q8 activation precision");
            }
        // Row-invariant steps of decode size (row_invariant; the one-row step included): ggml-cuda fuses a norm's RMS_NORM, its
        // weight's MUL and the next ADD (a residual) or ROPE into one kernel, which rounds a row unlike the unfused chain, and
        // whether it fuses follows the graph around the chain (which nodes sit between, the allocator's placements), not the
        // row: a one-row step and a verify window rounded the same row's norm apart, and its logits by up to 2e-2 (Gemma 4,
        // Qwen3.5 MoE, Qwen4Exp synthetic models, A40; GgmlVerifyWindowRowInvarianceTests). The norm's MUL is an output, which
        // ggml-cuda fuses with nothing after it: the norm and its weight still fuse (two multiplies, the unfused chain's bits),
        // the ADD and the ROPE run on their own in every such step. (The mode had run these graphs with no fusion at all.)
        if (row_invariant(g) && g->widest_product_rows <= kRowInvariantRows)
            for (int i = 0; i < ggml_graph_n_nodes(g->graph); i++)
            {
                ggml_tensor* node = ggml_graph_node(g->graph, i);
                if (node->op == GGML_OP_MUL && ((node->src[0] != nullptr && node->src[0]->op == GGML_OP_RMS_NORM)
                                                || (node->src[1] != nullptr && node->src[1]->op == GGML_OP_RMS_NORM)))
                    ggml_set_output(node);
            }
        // Row-invariant steps (row_invariant): a float matrix's one-column product that ggml-cuda would fuse with its gate
        // product and activation (or its bias) in one mat-vec rounds apart from the unfused chain a step of several rows
        // computes (F16 weights and float experts, GgmlCudaRowInvariantOpsTests), where a quantized matrix's fused product
        // is the unfused chain's bits. Such a product is an output, which ggml-cuda fuses with nothing.
        if (row_invariant(g))
            for (int i = 0; i < ggml_graph_n_nodes(g->graph); i++)
            {
                ggml_tensor* node = ggml_graph_node(g->graph, i);
                const bool one_column = (node->op == GGML_OP_MUL_MAT && node->ne[1] == 1 && node->ne[2] == 1 && node->ne[3] == 1)
                    || (node->op == GGML_OP_MUL_MAT_ID && node->ne[2] == 1);
                const ggml_tensor* w = node->src[0];
                if (!one_column || w == nullptr || (w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_BF16))
                    continue;
                while (w->view_src != nullptr) w = w->view_src;
                if (const Leaf* leaf = leaf_of(g, w); leaf != nullptr && leaf->role == LEAF_WEIGHT) ggml_set_output(node);
            }
        if (!g->int4_weights.empty() && g->host_moe.empty()) gather_products_of_one_input(g->graph);
        // Before allocation: reordering after lifetime planning would invalidate the alias plan (and a
        // reorder would move nodes across a pause).
        if (g->reorder && g->host_moe.empty())
        {
#if defined(TSG_GGML_USE_METAL)
            const SequenceNodeOrder order(g);
#endif
            optimize_graph_for_metal(g->ctx, g->graph);
        }
        // ggml-cuda's fusions (the routed experts' weighted sum, its top-k MoE and GLU products) on a family's request
        // (GraphProgram.BackendFusions): the backend's optimizer hook asks for the allocation dependencies that keep a fused
        // kernel's inputs apart from its output; without them a prompt step's allocator reused the route weights' memory for
        // the sum and the fusion declined (its memory-range check). It moves the nodes of a recurrent layer's fused steps
        // together, and more only with GGML_CUDA_GRAPH_OPT=1. Since ggml 1.3 it also asks for scheduler scratch: a fused
        // RMS_NORM -> MUL writes its rows as q8_1 there for the decode-size quantized products that read them, which then
        // skip their own quantization. The nodes that carry these requests leave the graph once it is allocated
        // (tsg_drop_allocation_nodes).
        else if (g->backend_fusions && g_backend_type == BACKEND_TYPE_CUDA && g->host_moe.empty()
                 && graph_backend(g) != nullptr)
            tsg_optimize_graph_with_alloc_dependencies(graph_backend(g), g->ctx, g->graph, &g->optimizer_storage);
        // Otherwise ggml-metal still fuses the graph's chains when it encodes them, and runs independent neighbours
        // concurrently: without the fusions' allocation dependencies the allocator hands a fused kernel's input to a
        // concurrent node (Qwen3.6-35B-A3B decoded two different texts in alternate runs on an M5 Pro).
        else if (g_backend_type == BACKEND_TYPE_METAL) tsg_add_metal_fusion_alloc_dependencies(g->ctx, g->graph);

        ggml_backend_dev_t dev = ggml_backend_get_device(graph_backend(g));
        if (!g->seam_rows.empty() && g->seam_rows.begin()->second.first->buffer == nullptr)
        {
            // The host-expert pauses' shared rows: one buffer of the graph's own, so the allocator neither places nor
            // frees them.
            ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(graph_backend(g));
            const std::size_t align = ggml_backend_buft_get_alignment(buft);
            std::size_t total = 0;
            for (const auto& [shape, pair] : g->seam_rows)
                for (ggml_tensor* t : { pair.first, pair.second })
                    total += (ggml_backend_buft_get_alloc_size(buft, t) + align - 1) / align * align;
            ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, total);
            if (buf == nullptr) throw std::runtime_error("graph builder: allocating the host-expert pause rows failed");
            g->ephemeral.emplace_back(buf);
            char* base = static_cast<char*>(ggml_backend_buffer_get_base(buf));
            std::size_t offset = 0;
            for (const auto& [shape, pair] : g->seam_rows)
                for (ggml_tensor* t : { pair.first, pair.second })
                {
                    if (ggml_backend_tensor_alloc(buf, t, base + offset) != GGML_STATUS_SUCCESS)
                        throw std::runtime_error("graph builder: binding the host-expert pause rows failed");
                    offset += (ggml_backend_buft_get_alloc_size(buft, t) + align - 1) / align * align;
                }
        }
        bool fresh_weights = false;   // a weight got a new device copy
        FreshStates fresh;
        if (g_backend_type == BACKEND_TYPE_CPU) bind_cpu_weights(g);
        for (Leaf& leaf : g->leaves)
        {
            leaf.uploaded = !leaf.host_only;
            if (leaf.repacked)
            {
                leaf.uploaded = false;
                continue;
            }
            if (leaf.role == LEAF_INPUT || leaf.data == nullptr || leaf.host_only) continue;
            if (leaf.packed && !ggml_hash_contains(&g->graph->visited_hash_set, leaf.tensor))
            {
                leaf.uploaded = false;   // its products read the packed copy
                continue;
            }
            if (bind_leaf(g, dev, leaf, fresh, fresh_weights))
            {
                leaf.uploaded = false;
                continue;
            }
            // Compute memory: the allocator must neither reuse nor clobber it before it is read.
            ggml_set_input(leaf.tensor);
            // A state is written back to its host bytes after the run (TSGgml_GraphRun): its memory must stay its own to the
            // end, or a program that only reads it (a projection kept from an earlier program) writes back whatever reused
            // that memory after the last read (ggml-alloc frees inputs, never outputs).
            if (leaf.role == LEAF_STATE) ggml_set_output(leaf.tensor);
        }
        zero_fresh_states(g, fresh);
        for (const Output& o : g->outputs) ggml_set_output(o.tensor);
#if defined(TSG_GGML_USE_CUDA)
        // The DiT offload's int8 and FP8 routes keep what they derive from a weight by its device address (as MiniMax-H3's
        // graphs do after their uploads): a new device copy may sit where another weight's was.
        if (fresh_weights && (g->dit_regions > 0 || g->wide_token_products) && g_backend_type == BACKEND_TYPE_CUDA)
        {
            tsg_cuda_q4k_gemm_forget_weights();
            tsg_cuda_f16_gemm_forget_weights();
        }
#else
        (void) fresh_weights;
#endif
#if defined(TSG_GGML_USE_METAL)
        // The int8 route keeps a weight's rows by its data address too (tsg_metal_w8a8.h).
        if (fresh_weights && g->wide_token_products && g_backend_type == BACKEND_TYPE_METAL) tsg::metal_wide_int8_forget();
#endif
        // Kept to the run's end: the candidates the host reads, and the logits a tied or non-finite row is read from.
        for (GreedyHead& h : g->greedy)
        {
            for (ggml_tensor* t : { h.logits, h.ids, h.values, h.sums }) ggml_set_output(t);
            if (h.mask != nullptr) ggml_set_output(h.mask);
            h.host_ids.assign(static_cast<std::size_t>(h.k * h.rows), 0);
            h.host_values.assign(static_cast<std::size_t>(h.k * h.rows), 0.0f);
            h.host_sums.assign(static_cast<std::size_t>(h.rows), 0.0f);
        }

        // Place aliased op results inside their (persistent) base buffers, so the op writes the
        // state in place. A base living in compute memory cannot host it: run the fallback copy.
        // Either is a write of its own: the op runs also where no other node reads it (a verify window's commit).
        for (auto& a : g->aliases)
        {
            a.resident = a.base->buffer != nullptr && a.base->data != nullptr && a.node->data == nullptr
                && a.offset + ggml_nbytes(a.node) <= ggml_nbytes(a.base)
                && ggml_backend_tensor_alloc(a.base->buffer, a.node, static_cast<char*>(a.base->data) + a.offset) == GGML_STATUS_SUCCESS;
            ggml_build_forward_expand(g->graph, a.resident ? a.node : a.fallback);
        }
        if (!g->host_moe.empty() && !tsg::host_moe_build_segment_ends(g->graph, g->host_moe, g->seg_end, "graph builder"))
            return false;
        pack_run_inputs(g);

        // Once the graph is allocated (an output flag set before would keep the node's memory to the graph's end): no
        // ggml-metal fusion reads a node of its own kernel, which it never writes, as a step's other operand (Wan's
        // n + n * s modulation after a norm; ggml_ops_graph_optimize.h).
        const auto refuse_self_reading_fusions = [g]()
        {
            if (g_backend_type == BACKEND_TYPE_METAL) tsg_refuse_metal_self_reading_fusions(g->graph);
        };
        // A one-shot graph borrows the backend's persistent, reused compute allocator (the
        // memory the fused graphs share, grown on demand); a graph that will be replayed keeps
        // its own, so no other graph can reuse its intermediates between runs.
        if (!g->replayable && alloc_graph_reuse_gallocr(g->graph))
        {
            g->allocation_nodes = tsg_drop_allocation_nodes(g->graph, g->optimizer_storage);
            refuse_self_reading_fusions();
            g->built = true;
            return true;
        }
        g->galloc = new_graph_allocator(graph_backend(g));
#if defined(TSG_GGML_USE_METAL)
        // A step whose kernels run as early as what they read allows (tsg_metal_encoder.h): a result's memory is handed on about two
        // layers behind its last reader, as far as a kernel goes ahead, or a node waits for readers that have nothing to do with it.
        if (!g->ranked && g->host_moe.empty() && step_joins(g))
            tsg_reuse_memory_late(ggml_backend_get_default_buffer_type(graph_backend(g)), g->ctx, g->graph, g->optimizer_storage, nodes_ahead(g->graph),
                                  /*nodes*/ 96, /*bytes*/ std::size_t(4) << 20);
#endif
        if (g->galloc == nullptr || !ggml_gallocr_alloc_graph(g->galloc, g->graph))
        {
            set_last_error("graph builder: failed to allocate the graph's compute memory.");
            return false;
        }
        if (vram_log_enabled()) vram_log("graph-arena(replayable)", static_cast<std::int64_t>(ggml_gallocr_get_buffer_size(g->galloc, 0)));
        g->allocation_nodes = tsg_drop_allocation_nodes(g->graph, g->optimizer_storage);
        refuse_self_reading_fusions();
        g->graph->uid = next_replay_uid();
        g->replayable = true;
        g->built = true;
        return true;
    }
}

/// Decode-size ggml-cuda products compute each row as its one-row step does (see row_invariant_decode); 0 turns it off.
TSG_EXPORT void TSGgml_SetRowInvariantDecode(int enabled) { g_row_invariant_decode.store(enabled != 0 ? 1 : 0); }

TSG_EXPORT int TSGgml_GetRowInvariantDecode() { return g_row_invariant_decode.load(); }

namespace { std::atomic<std::int64_t> g_forgotten_graph_records{ 0 }; }

// Diagnostics, read-only: ggml-cuda's graph table summed over the context's devices (tsg_cuda_graph_census): out[0] records
// (ggml-cuda keeps one a run of nodes it is handed, keyed by the run's first node: a tensor-parallel rank's graph is a run a
// segment between its exchanges),
// out[1] their node property bytes, out[2] CUDA graph instances, out[3] enabled records. Call it while nothing runs.
TSG_EXPORT int TSGgml_CudaGraphCensus(std::int64_t* out, int n)
{
    if (out == nullptr || n < 4) return 0;
    for (int i = 0; i < 4; i++) out[i] = 0;
#if defined(TSG_GGML_USE_CUDA)
    if (g_backend_type != BACKEND_TYPE_CUDA) return 0;
    const int devices = tsg::g_device_count.load(std::memory_order_acquire);
    for (int r = 0; r < devices; r++)
    {
        ggml_backend_t backend = g_device_states[r].backend;
        if (backend == nullptr) continue;
        long long one[4] = {};
        if (!tsg_cuda_graph_census(backend, one)) return 0;
        for (int i = 0; i < 4; i++) out[i] += one[i];
    }
    return 1;
#else
    return 0;
#endif
}

TSG_EXPORT void* TSGgml_GraphCreate(int max_nodes, int replay_flags, int reorder)
{
    try
    {
        if (!ensure_backend()) return nullptr;
        if (max_nodes < 16) max_nodes = 16;
        // Row-invariant steps lower some ops into a few nodes more (row_invariant): room for them.
        if (row_invariant_decode()) max_nodes = max_nodes + max_nodes / 2 + 256;
        auto* g = new TsgGraph();
        g->rank = g_active_rank;
        g->max_nodes = max_nodes;
        g->replayable = replay_flags != 0;
#if defined(TSG_GGML_USE_CUDA)
        // Existing callers pass 0 or 1. Bit 1 prefers one capture for the bound decode program.
        g->prefer_whole_cuda_replay = (replay_flags & 2) != 0;
#endif
        g->reorder = reorder != 0;
        ggml_init_params params{};
        params.mem_size = ggml_tensor_overhead() * static_cast<std::size_t>(max_nodes) * 2
                          + ggml_graph_overhead_custom(graph_slots(max_nodes), false);
        params.mem_buffer = nullptr;
        params.no_alloc = true;
        g->ctx = ggml_init(params);
        if (g->ctx == nullptr)
        {
            delete g;
            set_last_error("graph builder: ggml_init failed.");
            return nullptr;
        }
        return g;
    }
    catch (const std::exception& ex)
    {
        set_last_error(ex.what());
        return nullptr;
    }
}

TSG_EXPORT void TSGgml_GraphFree(void* handle)
{
    auto* g = static_cast<TsgGraph*>(handle);
    if (g == nullptr) return;
    ScopedRank scope(g->rank);
#if defined(TSG_GGML_USE_CUDA)
    // ggml-cuda's records of this graph's runs (keyed by each run's first node, an upstream implementation detail) go with it:
    // left to ggml-cuda's 10 s sweep, the records and CUDA graph instances of the graphs a cache evicted stayed while new ones
    // were made (GLM-5.3 Flash --tp 4 serving: ~3,300 instances, ~0.6 MB of host memory each, beside 32 graphs alive; D60).
    if (g_backend_type == BACKEND_TYPE_CUDA && g->graph != nullptr && g->built && g_backend != nullptr)
    {
        const int nodes = ggml_graph_n_nodes(g->graph);
        std::vector<const void*> keys(static_cast<std::size_t>(nodes));
        for (int i = 0; i < nodes; i++) keys[static_cast<std::size_t>(i)] = ggml_graph_node(g->graph, i);
        tsg_cuda_forget_graphs(g_backend, keys.data(), nodes);
        g_forgotten_graph_records.fetch_add(1, std::memory_order_relaxed);
    }
#endif
    delete g;
}

// The model owns the mapped files until it has released all of its compiled graphs and this registration.
TSG_EXPORT std::int64_t TSGgml_PleUvaCreate(const void* const* shards, const void* const* mappings,
    const std::int64_t* rows, int count, const float* lut)
{
#if defined(TSG_GGML_USE_CUDA)
    try
    {
        if (!ensure_backend() || g_backend_type != BACKEND_TYPE_CUDA || inkling_backend() == nullptr) return 0;
        return tsg_ple_uva_create(g_backend, shards, mappings, rows, count, lut);
    }
    catch (const std::exception& ex)
    {
        set_last_error(ex.what());
        return 0;
    }
#else
    (void)shards; (void)mappings; (void)rows; (void)count; (void)lut;
    return 0;
#endif
}

TSG_EXPORT void TSGgml_PleUvaRelease(std::int64_t id)
{
#if defined(TSG_GGML_USE_CUDA)
    tsg_ple_uva_release(id);
#else
    (void)id;
#endif
}

// Allows a managed graph to lower its overwritten state to ordinary state with a legacy bridge.
TSG_EXPORT int TSGgml_GraphSupportsOverwrittenState() { return 1; }

// A leaf of `type` with `nd` extents; `data` is null only for an INPUT supplied per run.
TSG_EXPORT int TSGgml_GraphLeaf(void* handle, int role, int type, int nd, const std::int64_t* ne,
                                void* data, std::int64_t bytes)
{
    auto* g = static_cast<TsgGraph*>(handle);
    try
    {
        if (g == nullptr || g->built || nd < 1 || nd > 4 || ne == nullptr)
            throw std::runtime_error("graph builder: bad leaf (or graph already built)");
        ggml_tensor* t = ggml_new_tensor(g->ctx, static_cast<ggml_type>(type), nd, ne);
        if (t == nullptr) throw std::runtime_error("graph builder: leaf allocation failed");
        if (static_cast<std::size_t>(bytes) < ggml_nbytes(t) && data != nullptr)
            throw std::runtime_error("graph builder: leaf host buffer is smaller than its tensor");
        const bool overwritten = role == LEAF_OVERWRITTEN_STATE;
        g->leaf_at.emplace(t, g->leaves.size());
        g->leaves.push_back({ t, data, data != nullptr ? ggml_nbytes(t) : 0,
                              overwritten ? LEAF_STATE : role, true, false, false, overwritten });
        if (role == LEAF_INPUT) ggml_set_input(t);
        return push(g, t);
    }
    catch (const std::exception& ex)
    {
        set_last_error(ex.what());
        return -1;
    }
}

TSG_EXPORT int TSGgml_GraphOp(void* handle, int op, const int* srcs, int nsrc,
                              const std::int64_t* ip, int nip, const float* fp, int nfp)
{
    auto* g = static_cast<TsgGraph*>(handle);
    try
    {
        if (g == nullptr || g->built) throw std::runtime_error("graph builder: no graph, or graph already built");
        // The schema's structure first (the managed builder checks the same table; this guards other callers and a
        // managed side built from another schema).
        const std::string malformed = tsg::graph_schema::check(op, nsrc, nip, nfp);
        if (!malformed.empty()) throw std::runtime_error(malformed);
        if (g->serving >= 0)   // one kernel computes the region
        {
            if (op == OP_CPY || op == OP_SET_ROWS) g->regions[static_cast<std::size_t>(g->serving)].writes = true;   // its state writes too
            return push_skipped(g);
        }
        return push(g, build_op(g, op, srcs, nsrc, ip, nip, fp, nfp));
    }
    catch (const std::exception& ex)
    {
        set_last_error(ex.what());
        return -1;
    }
}

// The outputs (by their TSGgml_GraphOutput order) the next runs leave on the device for TSGgml_GraphHandOff; the others are
// downloaded as usual. n = 0 keeps none.
TSG_EXPORT int TSGgml_GraphKeepOutputs(void* handle, const int* outputs, int n)
{
    auto* g = static_cast<TsgGraph*>(handle);
    if (g == nullptr) { set_last_error("graph builder: no graph."); return 0; }
    for (Output& o : g->outputs) o.kept = false;
    for (int i = 0; i < n; i++)
    {
        if (outputs[i] < 0 || outputs[i] >= static_cast<int>(g->outputs.size()))
        {
            set_last_error("graph builder: a kept output index is out of range.");
            return 0;
        }
        g->outputs[static_cast<std::size_t>(outputs[i])].kept = true;
    }
    return 1;
}

// A copy of kept output `output` of the graph's last run on device `target_rank`, ordered behind that run on the devices'
// streams (the host waits for nothing): the handle a later run's input binds (TSGgml_DeviceRowsRegister). ggml_vulkan: the
// rows read into reused host memory once, which the later run uploads (path 3). Null on other backends or where the output is
// not kept. *path: how it moved (1 one device, 3 through the link's page-locked buffer or ggml_vulkan's host memory:
// GraphHandOffPath; never 2, peer to peer: the links do not enable peer access).
TSG_EXPORT void* TSGgml_GraphHandOff(void* handle, int output, int target_rank, int* path)
{
    if (path != nullptr) *path = 0;
    auto* g = static_cast<TsgGraph*>(handle);
    try
    {
        // ggml_vulkan: the rows read into reused host memory once (the run left them in its device's memory, kept), which the
        // next stage's run uploads as its input; ordered by the host (ggml-vulkan's runs and copies wait for their device).
        if (g != nullptr && g_backend_type == BACKEND_TYPE_VULKAN)
        {
            if (output < 0 || output >= static_cast<int>(g->outputs.size()) || !g->outputs[static_cast<std::size_t>(output)].kept
                || g->runs == 0)
                return nullptr;
            (void) target_rank;
            const ggml_tensor* rows = g->outputs[static_cast<std::size_t>(output)].tensor;
            {
                ScopedRank scope(g->rank);
                if (!ensure_backend()) return nullptr;
                sync_backend(graph_backend(g));
            }
            HostRows* r = host_rows_take(ggml_nbytes(rows));
            ggml_backend_tensor_get(rows, r->data.get(), 0, r->bytes);
            if (path != nullptr) *path = 3;
            return r;
        }
#if defined(TSG_GGML_USE_CUDA)
        if (g == nullptr || g_backend_type != BACKEND_TYPE_CUDA || output < 0 || output >= static_cast<int>(g->outputs.size())
            || !g->outputs[static_cast<std::size_t>(output)].kept || g->runs == 0)
            return nullptr;
        ggml_backend_t src = nullptr, dst = nullptr;
        {
            ScopedRank scope(g->rank);
            if (!ensure_backend()) return nullptr;
            src = graph_backend(g);
        }
        {
            ScopedRank scope(target_rank);
            if (!ensure_backend()) return nullptr;
            dst = g_backend;
        }
        void* rows = tsg_cuda_rows_hand_off(src, g->outputs[static_cast<std::size_t>(output)].tensor, dst, path);
        if (rows == nullptr) set_last_error("graph builder: no device memory for a stage's handed rows.");
        // A one-shot graph's kept output is in the device's shared compute memory: the next one-shot graph there waits for this
        // copy out of it before uploading into that memory.
        else if (!g->replayable) tsg_cuda_oneshot_mark(src);
        else
        {
            // A graph that replays keeps its own memory, where the kept output may sit in an input's after the input's last
            // read: its next run waits for this copy (not only for its own end) before its uploads rewrite that memory.
            g->upload_fence = tsg_cuda_upload_fence(src, g->upload_fence);
            g->async_pending = true;
        }
        return rows;
#else
        (void) g; (void) output; (void) target_rank; (void) path;
        return nullptr;
#endif
    }
    catch (const std::exception& ex)
    {
        set_last_error(ex.what());
        return nullptr;
    }
}

// Runs whose input names `token` (host bytes) take `rows` instead, device to device (until unregistered).
TSG_EXPORT int TSGgml_DeviceRowsRegister(void* rows, const void* token)
{
    if (rows == nullptr || token == nullptr) return 0;
    std::lock_guard<std::mutex> lk(g_device_rows_mu);
    g_device_rows[token] = rows;
    return 1;
}

TSG_EXPORT void TSGgml_DeviceRowsUnregister(const void* token)
{
    std::lock_guard<std::mutex> lk(g_device_rows_mu);
    g_device_rows.erase(token);
}

// The rows on the host (a read of a handed tensor): waits for their copy.
TSG_EXPORT int TSGgml_DeviceRowsDownload(void* rows, void* host, std::int64_t bytes)
{
    if (g_backend_type == BACKEND_TYPE_VULKAN)
    {
        const auto* r = static_cast<const HostRows*>(rows);
        if (r == nullptr || host == nullptr || bytes <= 0) return 0;
        std::memcpy(host, r->data.get(), std::min(static_cast<std::size_t>(bytes), r->bytes));
        return 1;
    }
#if defined(TSG_GGML_USE_CUDA)
    if (rows == nullptr || host == nullptr || bytes <= 0) return 0;
    try { tsg_cuda_rows_download(rows, host, static_cast<std::size_t>(bytes)); return 1; }
    catch (const std::exception& ex) { set_last_error(ex.what()); return 0; }
#else
    (void) rows; (void) host; (void) bytes;
    return 0;
#endif
}

TSG_EXPORT void TSGgml_DeviceRowsFree(void* rows)
{
    if (g_backend_type == BACKEND_TYPE_VULKAN)
    {
        host_rows_release(static_cast<HostRows*>(rows));
        return;
    }
#if defined(TSG_GGML_USE_CUDA)
    if (rows != nullptr) tsg_cuda_rows_free(rows);
#else
    (void) rows;
#endif
}

// Tests: ggml_cuda's stage links' page-locked bound (bytes; 0 the default), every link's buffer given back. Returns the bound
// before, or -1 without CUDA.
TSG_EXPORT std::int64_t TSGgml_TestStageStagingCap(std::int64_t bytes)
{
#if defined(TSG_GGML_USE_CUDA)
    try { return static_cast<std::int64_t>(tsg_cuda_stage_staging_cap_for_tests(static_cast<size_t>(std::max<std::int64_t>(0, bytes)))); }
    catch (const std::exception& ex) { set_last_error(ex.what()); return -1; }
#else
    (void) bytes;
    return -1;
#endif
}

// Tests: the page-locked bytes ggml_cuda's stage links hold, the most one holds, and the hand-offs that crossed in slices. 0
// without CUDA.
TSG_EXPORT int TSGgml_TestStageStagingCensus(std::int64_t* held, std::int64_t* most, std::int64_t* sliced)
{
#if defined(TSG_GGML_USE_CUDA)
    long long h = 0, m = 0, s = 0;
    tsg_cuda_stage_staging_census(&h, &m, &s);
    if (held != nullptr) *held = h;
    if (most != nullptr) *most = m;
    if (sliced != nullptr) *sliced = s;
    return 1;
#else
    (void) held; (void) most; (void) sliced;
    return 0;
#endif
}

// The graph op schema this library was built from (tsg_graph_ops.g.h): the managed side compares it with its own
// (TensorSharp.Graph.GraphOpSchema) when the GGML backend initializes and refuses a mismatch.
TSG_EXPORT const char* TSGgml_GraphSchemaHash()
{
    return tsg::graph_schema::kHash;
}

TSG_EXPORT int TSGgml_GraphSchemaVersion()
{
    return tsg::graph_schema::kVersion;
}

// Shape of a node (ne0..ne3) and its ggml type, so managed code can derive views and checks.
TSG_EXPORT int TSGgml_GraphShape(void* handle, int node, std::int64_t* ne_out, std::int64_t* nb_out, int* type_out)
{
    auto* g = static_cast<TsgGraph*>(handle);
    try
    {
        ggml_tensor* t = node_at(g, node);
        if (t == nullptr) return 0;
        for (int i = 0; i < 4; i++)
        {
            if (ne_out != nullptr) ne_out[i] = t->ne[i];
            if (nb_out != nullptr) nb_out[i] = static_cast<std::int64_t>(t->nb[i]);
        }
        if (type_out != nullptr) *type_out = static_cast<int>(t->type);
        return 1;
    }
    catch (const std::exception& ex)
    {
        set_last_error(ex.what());
        return 0;
    }
}

// A node whose value leaves the graph: downloaded to `data` after every run.
TSG_EXPORT int TSGgml_GraphOutput(void* handle, int node, void* data, std::int64_t bytes)
{
    auto* g = static_cast<TsgGraph*>(handle);
    try
    {
        if (g == nullptr || g->built) throw std::runtime_error("graph builder: no graph, or graph already built");
        ggml_tensor* t = node_at(g, node);
        if (GreedyHead* h = greedy_head_of(g, t))
        {
            // A greedy head's output: one id a row as its F32 value, written after the run (resolve_greedy_heads).
            if (data == nullptr || bytes < h->rows * static_cast<std::int64_t>(sizeof(float)) || h->out != nullptr)
                throw std::runtime_error("graph builder: a greedy head has one output of a float a row");
            h->out = static_cast<float*>(data);
            g->outputs.push_back({ t, nullptr, 0 });
            return 1;
        }
        if (data != nullptr && static_cast<std::size_t>(bytes) < ggml_nbytes(t))
            throw std::runtime_error("graph builder: output buffer is smaller than its node");
        if (t->type == GGML_TYPE_I32 && !ggml_is_contiguous(t))
            throw std::runtime_error("graph builder: an I32 output is read back as F32 values, so it must be contiguous");
        g->outputs.push_back({ t, data, data != nullptr ? ggml_nbytes(t) : 0, t->type == GGML_TYPE_I32 });
        return 1;
    }
    catch (const std::exception& ex)
    {
        set_last_error(ex.what());
        return 0;
    }
}

// A node run for its side effect (a cache or state write), in emission order.
TSG_EXPORT int TSGgml_GraphEffect(void* handle, int node)
{
    auto* g = static_cast<TsgGraph*>(handle);
    try
    {
        if (g == nullptr || g->built) throw std::runtime_error("graph builder: no graph, or graph already built");
        if (g->serving >= 0) return 1;   // (a store of the region is its kernel's, TSGgml_GraphOp; other effects only place ops)
        ggml_tensor* effect = node_at(g, node);
        // A store through a flat view (copy_into) enters the graph without the reshape nothing reads: ggml-cuda takes the
        // store into the kernel before it only where no other node reads the copy.
        if (effect->op == GGML_OP_RESHAPE && effect->src[0] != nullptr && effect->src[0]->op == GGML_OP_CPY) effect = effect->src[0];
        g->effects.push_back(effect);
        g->order.emplace_back(0, static_cast<int>(g->effects.size()) - 1);
        return 1;
    }
    catch (const std::exception& ex)
    {
        set_last_error(ex.what());
        return 0;
    }
}

// The program's products have thousands of rows (GraphProgram.WideTokenProducts), set before its first node: on ggml_cuda the
// run takes the DiT offload's wide routes (cuBLAS BF16 / int8 products, cuDNN attention) and GraphFusion's diffusion-
// transformer regions are served as the offload's fused nodes; other backends build and run the graph as before.
TSG_EXPORT int TSGgml_GraphWideTokenProducts(void* handle, int on)
{
    auto* g = static_cast<TsgGraph*>(handle);
    if (g == nullptr || g->built || !g->nodes.empty())
    {
        set_last_error("graph builder: WideTokenProducts is set on a graph before its first node.");
        return 0;
    }
    g->wide_token_products = on != 0;
    return 1;
}

// The wide routes of a WideTokenProducts program (GgmlWideTokenRoutes, its profile's), set with it before its first node: products
// take cuBLAS BF16 from `min_rows` rows; `flags` bit 0: Q6_K weights too, bit 1: cuDNN takes strided queries, bit 2: BF16
// weights keep ggml's products, bit 3: Q5_K weights too. Without it a program takes MiniMax-H3's routes.
TSG_EXPORT int TSGgml_GraphWideTokenRoutes(void* handle, std::int64_t min_rows, int flags)
{
    auto* g = static_cast<TsgGraph*>(handle);
    if (g == nullptr || g->built || !g->nodes.empty() || min_rows <= 0)
    {
        set_last_error("graph builder: wide routes are set on a graph before its first node, with a positive row count.");
        return 0;
    }
    g->wide_token_products = true;
    g->wide_routes.min_rows = min_rows;
    g->wide_routes.q6k = (flags & 1) != 0;
    g->wide_routes.strided_attention = (flags & 2) != 0;
    g->wide_routes.float_weights_on_ggml = (flags & 4) != 0;
    g->wide_routes.q5k = (flags & 8) != 0;
    return 1;
}

// Whether the active rank's backend runs ggml_flash_attn_ext on these operands (ggml_backend_supports_op): queries
// [head_dim, q_rows, heads] F32, keys and values [head_dim, kv_rows, heads] of `kv_type`, an F16 mask [mask_cols,
// mask_rows] (mask_cols 0: none) and accumulation `prec`. A program emitter that reproduces a native builder's choice
// between flash and explicit attention asks before it emits (Qwen-Image-2.1's denoiser, as its retired graph did).
// 1 = supported, 0 = not, -1 = no backend.
TSG_EXPORT int TSGgml_FlashAttnSupported(std::int64_t head_dim, std::int64_t q_rows, std::int64_t kv_rows, std::int64_t heads,
                                         int kv_type, std::int64_t mask_cols, std::int64_t mask_rows, int prec)
{
    if (!ensure_backend() || g_backend == nullptr) return -1;
    if (head_dim <= 0 || q_rows <= 0 || kv_rows <= 0 || heads <= 0 || kv_type < 0 || kv_type >= GGML_TYPE_COUNT) return 0;
    ggml_init_params params{ ggml_tensor_overhead() * 8, nullptr, true };
    ggml_context* ctx = ggml_init(params);
    if (ctx == nullptr) return 0;
    ggml_tensor* q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim, q_rows, heads);
    ggml_tensor* k = ggml_new_tensor_3d(ctx, static_cast<ggml_type>(kv_type), head_dim, kv_rows, heads);
    ggml_tensor* v = ggml_new_tensor_3d(ctx, static_cast<ggml_type>(kv_type), head_dim, kv_rows, heads);
    ggml_tensor* mask = mask_cols > 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, mask_cols, mask_rows) : nullptr;
    ggml_tensor* fa = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f, 0.0f, 0.0f);
    ggml_prec_set_acc(fa, static_cast<ggml_prec>(prec));
    const int supported = ggml_backend_supports_op(g_backend, fa) ? 1 : 0;
    ggml_free(ctx);
    return supported;
}

// The backend's fusions get their allocation dependencies (GraphProgram.BackendFusions), set before the graph's first node:
// build() runs ggml-cuda's graph optimizer hook before allocating.
TSG_EXPORT int TSGgml_GraphBackendFusions(void* handle, int on)
{
    auto* g = static_cast<TsgGraph*>(handle);
    if (g == nullptr || g->built || !g->nodes.empty())
    {
        set_last_error("graph builder: BackendFusions is set on a graph before its first node.");
        return 0;
    }
    g->backend_fusions = on != 0;
    return 1;
}

/// A decoder's decode step or verify window (GraphProgram.RowSteps): with the row-invariant steps on
/// (TSGgml_SetRowInvariantDecode) each of its rows is computed as the one-row step computes it. Every graph not marked keeps
/// ggml's kernels and fusions. Set before the graph's first node.
TSG_EXPORT int TSGgml_GraphRowSteps(void* handle, int on)
{
    auto* g = static_cast<TsgGraph*>(handle);
    if (g == nullptr || g->built || !g->nodes.empty())
    {
        set_last_error("graph builder: RowSteps is set on a graph before its first node.");
        return 0;
    }
    g->row_steps = on != 0;
    return 1;
}

/// One rank's graph of a ranked run (TSGgml_GraphRunRanked, GgmlGraphExecutor.CompileForRank): that run executes ggml's own
/// nodes between the ranks' sums, so a region is lowered to those and never to a DiT offload node. Set before the graph's
/// first node.
TSG_EXPORT int TSGgml_GraphRanked(void* handle, int on)
{
    auto* g = static_cast<TsgGraph*>(handle);
    if (g == nullptr || g->built || !g->nodes.empty())
    {
        set_last_error("graph builder: Ranked is set on a graph before its first node.");
        return 0;
    }
    g->ranked = on != 0;
    return 1;
}

/// A drafter's step (IGraphExecutor.Drafting): its proposals are verified, so its steps of several rows keep ggml's own
/// kernels where row-invariant steps (TSGgml_SetRowInvariantDecode) would compute each row as a one-row step.
TSG_EXPORT int TSGgml_GraphDrafting(void* handle, int on)
{
    auto* g = static_cast<TsgGraph*>(handle);
    if (g == nullptr || g->built || !g->nodes.empty())
    {
        set_last_error("graph builder: Drafting is set on a graph before its first node.");
        return 0;
    }
    g->drafting = on != 0;
    return 1;
}

/// The program's products of INT4 weights in groups of 256 round each token's activations to int8, a scale a group
/// (GraphProgram.TokenInt8Activations), where the backend has kernels for it; elsewhere, and for every other weight, the
/// products run as stored. Set before the graph's first node.
TSG_EXPORT int TSGgml_GraphTokenInt8Activations(void* handle, int on)
{
    auto* g = static_cast<TsgGraph*>(handle);
    if (g == nullptr || g->built || !g->nodes.empty())
    {
        set_last_error("graph builder: TokenInt8Activations is set on a graph before its first node.");
        return 0;
    }
    g->token_int8_activations = on != 0;
    return 1;
}

/// The program's dense products of many rows may round them to INT8, a scale for 32 inputs (GraphProgram.PromptInt8Activations), where the backend
/// has kernels that gain by it (ggml_metal: tsg_metal_int8_rows.h). Set before the graph's first node.
TSG_EXPORT int TSGgml_GraphPromptInt8Activations(void* handle, int on)
{
    auto* g = static_cast<TsgGraph*>(handle);
    if (g == nullptr || g->built || !g->nodes.empty())
    {
        set_last_error("graph builder: PromptInt8Activations is set on a graph before its first node.");
        return 0;
    }
    g->prompt_int8 = on != 0;
    return 1;
}

/// The program's products of a few rows with several quantized matrices may run as one node (GraphProgram.GroupedRowProducts), where the backend has
/// a kernel for it (ggml_cuda: tsg_grouped_products.h). Set before the graph's first node.
TSG_EXPORT int TSGgml_GraphGroupedRowProducts(void* handle, int on)
{
    auto* g = static_cast<TsgGraph*>(handle);
    if (g == nullptr || g->built || !g->nodes.empty())
    {
        set_last_error("graph builder: GroupedRowProducts is set on a graph before its first node.");
        return 0;
    }
    g->grouped_row_products = on != 0;
    return 1;
}

/// Diagnostics: what ggml_cuda's graphs took TensorSharp's kernels for since the process started, counted as one is built: `which` 0 the products that ran
/// together with others (TSG_GROUPED_PRODUCTS), 1 the layers' routed experts (TSG_ROUTED_EXPERTS).
TSG_EXPORT std::int64_t TSGgml_CudaStepNodes(int which) { return (which == 1 ? g_expert_nodes : g_grouped_products).load(std::memory_order_relaxed); }

/// Whether the initialized backend has kernels for those products (tsg_int4_groups.h).
TSG_EXPORT int TSGgml_TokenInt8Products()
{
    return g_backend != nullptr && tsg::int4_groups_available(g_backend) ? 1 : 0;
}

/// Which products of routed experts TensorSharp's kernels take on ggml_metal (tsg_metal_kq.h): 0 none, 1 the shapes they were
/// measured faster on, 2 every shape they compute, -1 the default. For tests and measurements; graphs built before a change
/// keep their nodes.
TSG_EXPORT void TSGgml_SetMetalGroupedExperts(int mode)
{
#if defined(TSG_GGML_USE_METAL)
    tsg::metal_kq_set_mode(mode);
#else
    (void) mode;
#endif
}

TSG_EXPORT int TSGgml_GetMetalGroupedExperts()
{
#if defined(TSG_GGML_USE_METAL)
    return tsg::metal_kq_mode();
#else
    return 0;
#endif
}

/// Which parts of a decode or verify step TensorSharp's step kernels take on ggml_metal (tsg_metal_step.h, MetalStepPart): a
/// mask, 0 none, -1 the default. For tests and measurements; graphs built before a change keep their nodes.
TSG_EXPORT void TSGgml_SetMetalStepKernels(int mask)
{
#if defined(TSG_GGML_USE_METAL)
    tsg::metal_step_set_parts(mask);
#else
    (void) mask;
#endif
}

TSG_EXPORT int TSGgml_GetMetalStepKernels()
{
#if defined(TSG_GGML_USE_METAL)
    return tsg::metal_step_parts();
#else
    return 0;
#endif
}

/// Whether those kernels run on the initialized backend's GPU, whatever the mask.
TSG_EXPORT int TSGgml_MetalStepKernelsRun()
{
#if defined(TSG_GGML_USE_METAL)
    return g_backend != nullptr && tsg::metal_step_runs(g_backend) ? 1 : 0;
#else
    return 0;
#endif
}

/// Which kernels a step asked for that this device turned out not to run, a bit each for a step's (tsg_metal_step.h), a prompt's attention
/// (tsg_metal_prompt_attn.h) and its index (tsg_metal_prompt_picks.h): that step failed, and graphs built since are without them.
TSG_EXPORT int TSGgml_MetalKernelsLeftOut()
{
#if defined(TSG_GGML_USE_METAL)
    return (tsg::metal_step_withdrawn() ? 1 : 0) | (tsg::metal_prompt_attention_withdrawn() ? 2 : 0) | (tsg::metal_prompt_picks_withdrawn() ? 4 : 0);
#else
    return 0;
#endif
}

/// Whether the kernels of a gated delta-net layer (tsg_metal_gdn_step.h) take a step on the initialized backend's GPU: by the mask
/// above too, or with `whatever_the_parts` whether they run there at all.
TSG_EXPORT int TSGgml_MetalDeltaNetStepRuns(int whatever_the_parts)
{
#if defined(TSG_GGML_USE_METAL)
    if (g_backend == nullptr || g_backend_type != BACKEND_TYPE_METAL) return 0;
    return (whatever_the_parts != 0 ? tsg::metal_gdn_step_runs(g_backend) : tsg::metal_gdn_step_available(g_backend)) ? 1 : 0;
#else
    (void) whatever_the_parts;
    return 0;
#endif
}

/// Whether the kernels of a gated delta-product layer (tsg_delta_product.h) take a step on the initialized backend's GPU.
TSG_EXPORT int TSGgml_MetalDeltaProductRuns()
{
#if defined(TSG_GGML_USE_METAL)
    return g_backend != nullptr && g_backend_type == BACKEND_TYPE_METAL && tsg::metal_delta_product_available(g_backend) ? 1 : 0;
#else
    return 0;
#endif
}

/// Whether a step's attention kernels (tsg_metal_step_attn.h) take heads of this shape.
TSG_EXPORT int TSGgml_MetalStepAttentionTakes(int head_dim, int heads, int kv_heads)
{
#if defined(TSG_GGML_USE_METAL)
    return tsg::metal_step_attn_takes_heads(head_dim, heads, kv_heads) ? 1 : 0;
#else
    (void) head_dim;
    (void) heads;
    (void) kv_heads;
    return 0;
#endif
}

/// The same for the kernels of a step's attention (tsg_metal_step_attn.h).
TSG_EXPORT int TSGgml_MetalStepAttentionRuns(int whatever_the_parts)
{
#if defined(TSG_GGML_USE_METAL)
    if (g_backend == nullptr || g_backend_type != BACKEND_TYPE_METAL) return 0;
    return (whatever_the_parts != 0 ? tsg::metal_step_attn_runs(g_backend) : tsg::metal_step_attn_available(g_backend)) ? 1 : 0;
#else
    (void) whatever_the_parts;
    return 0;
#endif
}

/// The same for the kernels of an attention without a mask (tsg_metal_full_attn.h).
TSG_EXPORT int TSGgml_MetalFullAttentionRuns(int whatever_the_parts)
{
#if defined(TSG_GGML_USE_METAL)
    if (g_backend == nullptr || g_backend_type != BACKEND_TYPE_METAL) return 0;
    return (whatever_the_parts != 0 ? tsg::metal_full_attention_runs(g_backend) : tsg::metal_full_attention_available(g_backend)) ? 1 : 0;
#else
    (void) whatever_the_parts;
    return 0;
#endif
}

/// The same for the kernels of a prompt's attention (tsg_metal_prompt_attn.h).
TSG_EXPORT int TSGgml_MetalPromptAttentionRuns(int whatever_the_parts)
{
#if defined(TSG_GGML_USE_METAL)
    if (g_backend == nullptr || g_backend_type != BACKEND_TYPE_METAL) return 0;
    return (whatever_the_parts != 0 ? tsg::metal_prompt_attention_runs(g_backend) : tsg::metal_prompt_attention_available(g_backend)) ? 1 : 0;
#else
    (void) whatever_the_parts;
    return 0;
#endif
}

/// Diagnostics: the nodes those encoded since the process started, `which` 0 all of them, 1 those over chosen cells, or 2 the nodes that
/// choose cells by an index (tsg_metal_prompt_picks.h); 0 on every other backend.
TSG_EXPORT std::int64_t TSGgml_MetalPromptAttentionNodes(int which)
{
#if defined(TSG_GGML_USE_METAL)
    return which == 2 ? tsg::metal_prompt_picks_nodes() : tsg::metal_prompt_attention_nodes(which != 0);
#else
    (void) which;
    return 0;
#endif
}

/// Whether a prompt's delta-net layers can run in blocks on the initialized backend's GPU (tsg_gdn_blocks.metal), whatever the mask.
TSG_EXPORT int TSGgml_MetalDeltaNetBlocksRun()
{
#if defined(TSG_GGML_USE_METAL)
    return g_backend_type == BACKEND_TYPE_METAL && g_backend != nullptr && tsg::metal_step_gdn_runs(g_backend) ? 1 : 0;
#else
    return 0;
#endif
}

/// Diagnostics: the nodes those kernels encoded since the process started, `which` 0 all of them, 1 the prompts' n-gram layers
/// (TSG_GRAPH_STEP_NGRAM), 2 the products of a few rows and a K-quant matrix (TSG_METAL_FEW_DENSE), 3 a prompt's in INT8 (TSG_METAL_INT8_DENSE), 5 the
/// routers of a few rows (TSG_METAL_FEW_ROUTES), or 4, which are not among those of 0, a prompt's routed experts in INT8. Then what the nodes' encoder did
/// (tsg_metal_encoder.h): 6 the kernels, 7 the phases they ran in, 8 the kernels that bound memory they had not named. And 9 the matrices unpacked for a
/// prompt's INT8 products (TSG_METAL_INT8_PLANES). 0 on every other backend.
TSG_EXPORT std::int64_t TSGgml_MetalStepNodes(int which)
{
#if defined(TSG_GGML_USE_METAL)
    if (which == 2) return tsg::metal_few_dense_nodes();
    if (which == 3) return tsg::metal_int8_products();
    if (which == 4) return tsg::metal_int8_experts_count();
    if (which == 5) return tsg::metal_few_routes_nodes();
    if (which == 9) return tsg::metal_int8_matrices();
    if (which == 10) return tsg::metal_w4a8_tiled();
    if (which >= 6) return tsg::metal_nodes_count(which - 6);
    if (which != 0) return tsg::metal_step_nodes(true);
    return tsg::metal_step_nodes() + tsg::metal_gdn_step_nodes() + tsg::metal_delta_product_nodes() + tsg::metal_wide_nodes() + tsg::metal_draft_nodes()
        + tsg::metal_few_dense_nodes() + tsg::metal_few_routes_nodes() + tsg::metal_int8_products() + tsg::metal_step_attn_nodes()
        + tsg::metal_full_attention_nodes() + tsg::metal_prompt_attention_nodes(false) + tsg::metal_prompt_picks_nodes();
#else
    (void) which;
    return 0;
#endif
}

/// Whether the initialized backend runs prompt steps' routed experts on TensorSharp's kernels (tsg_metal_prompt_experts.h).
TSG_EXPORT int TSGgml_MetalPromptExperts()
{
#if defined(TSG_GGML_USE_METAL)
    return g_backend != nullptr && tsg::metal_prompt_experts_available(g_backend) ? 1 : 0;
#else
    return 0;
#endif
}

/// Diagnostics: the routed-expert products TensorSharp's block-quant kernels encoded on ggml_metal since the process started
/// (tsg_metal_kq.h); 0 on every other backend.
TSG_EXPORT std::int64_t TSGgml_MetalBlockQuantProducts()
{
#if defined(TSG_GGML_USE_METAL)
    return tsg::metal_kq_products();
#else
    return 0;
#endif
}

/// Test hook: graphs built from now on keep ggml-metal's products of routed experts (0) or take TensorSharp's kernels (1, the default).
TSG_EXPORT void TSGgml_MetalPromptExpertsEnable(int on)
{
#if defined(TSG_GGML_USE_METAL)
    tsg::metal_prompt_experts_enable(on);
    tsg::metal_few_experts_enable(on);
#else
    (void) on;
#endif
}

/// Diagnostics: the expert layers those kernels have computed in this process, of prompt steps and of steps of a few rows (tsg_metal_few_rows.h).
TSG_EXPORT std::int64_t TSGgml_MetalPromptExpertLayers()
{
#if defined(TSG_GGML_USE_METAL)
    return tsg::metal_prompt_experts_count() + tsg::metal_few_experts_nodes();
#else
    return 0;
#endif
}

/// Diagnostics: the packed copies of INT4 weights the process holds; their device bytes in `bytes` (nullable).
TSG_EXPORT int TSGgml_PackedInt4Copies(std::int64_t* bytes)
{
    std::int64_t held = 0;
    const int copies = tsg::int4_groups_census(held);
    if (bytes != nullptr) *bytes = held;
    return copies;
}

/// Diagnostics: the rotated INT8 copies of weights the process holds (tsg_int8_rot.h); their device bytes in `bytes` and the
/// seconds making them took in `seconds` (both nullable).
TSG_EXPORT int TSGgml_Int8RotCopies(std::int64_t* bytes, double* seconds)
{
    std::int64_t held = 0;
    double took = 0.0;
    const int copies = tsg::int8_rot_census(held, took);
    if (bytes != nullptr) *bytes = held;
    if (seconds != nullptr) *seconds = took;
    return copies;
}

// The FP4 types whose products quantize their activations to 8 bits (GraphProgram.Q8Nvfp4Activations: bit 1, NVFP4;
// GraphProgram.Q8Mxfp4Activations: bit 2, MXFP4), set before the graph's first node: build() asks ggml for GGML_PREC_Q8
// activations on every product of a matrix of those types. 0 asks for none.
TSG_EXPORT int TSGgml_GraphQ8Nvfp4Activations(void* handle, int types)
{
    auto* g = static_cast<TsgGraph*>(handle);
    if (g == nullptr || g->built || !g->nodes.empty())
    {
        set_last_error("graph builder: Q8Nvfp4Activations is set on a graph before its first node.");
        return 0;
    }
    if ((types & ~TSG_Q8_ACTIVATIONS_FP4) != 0)
    {
        set_last_error("graph builder: Q8Nvfp4Activations takes the FP4 type bits 1 (NVFP4) and 2 (MXFP4).");
        return 0;
    }
    g->q8_fp4_activations = types;
    return 1;
}

// One weight TSGgml_GraphPreloadWeights makes resident: its host bytes (the key of its device copy, as a graph's WEIGHT
// leaf binds it), their count, the ggml type and the extents.
struct TSGgmlPreloadWeight
{
    void* data;
    std::int64_t bytes;
    std::int32_t type;
    std::int32_t nd;
    std::int64_t ne[4];
};
static_assert(sizeof(TSGgmlPreloadWeight) == 56, "TSGgmlPreloadWeight must match the managed layout");

// Make `count` weights resident on the active device before a graph binds them, through MiniMax-H3's weight uploader
// (ggml_h3_upload.h: direct reads from a registered file mapping, else prefaulted parallel copies), into the device copies
// a WEIGHT leaf of the same host bytes binds (try_bind_cached_tensor), so the first graph that reads them uploads nothing.
// A weight the device cache does not take (a zero-copy host wrap) is left to the graph's binding. `uploaded` (nullable)
// receives how many were copied now. 1 on success, 0 with the error set.
//
// `wide` (-1: none): the weights are a wide program's projections (GraphProgram.WideTokenProducts), `wide` its routes' flag
// word (bit 2: float weights stay ggml's). Where --diffusion-products int8 runs their products in the rotated INT8 form
// (tsg_int8_rot.h) the rotated rows are made now, once, and the stored bytes are not kept on the device (a weight a narrower
// product still reads as stored is bound by that graph); `rotated` (nullable) receives how many were. Published rotated rows
// (an I8 weight registered with tsg::int8_rot_register_codes) go to the device as the form whatever `wide` says.
static int preload_weights(const TSGgmlPreloadWeight* items, int count, const char* tag, int* uploaded, int wide, int* rotated)
{
    try
    {
        if (uploaded != nullptr) *uploaded = 0;
        if (rotated != nullptr) *rotated = 0;
        if (count < 0 || (count > 0 && items == nullptr)) throw std::runtime_error("graph builder: bad weight preload list");
        if (!ensure_backend()) return 0;
        if (count == 0) { clear_last_error(); return 1; }
        // The weights the rotated INT8 form takes: its copies are made here, together (their stored bytes go through the
        // batched uploader into transient device memory and are converted there), and nothing of theirs is uploaded below.
        std::vector<char> formed(static_cast<std::size_t>(count), 0);
        {
            std::vector<tsg::Int8RotBatchItem> batch;
            std::vector<int> index;
            for (int i = 0; i < count; i++)
            {
                const TSGgmlPreloadWeight& w = items[i];
                if (w.data == nullptr || w.nd != 2 || w.type < 0 || w.type >= GGML_TYPE_COUNT) continue;
                tsg::Int8RotBatchItem item;
                bool published = false;
                if (!int8rot_weight(g_backend, w.data, w.type, w.ne[0], w.ne[1], wide, item.source, published)) continue;
                item.key = w.data;
                item.K = w.ne[0];
                item.N = w.ne[1];
                batch.push_back(item);
                index.push_back(i);
            }
            if (!batch.empty())
            {
                struct Span { ggml_tensor* t; const void* data; std::size_t bytes; };
                const auto upload = [](void* context, ggml_tensor* const* tensors, const void* const* data, const std::size_t* bytes,
                                       std::size_t n) {
                    std::vector<Span> spans;
                    spans.reserve(n);
                    for (std::size_t i = 0; i < n; i++) spans.push_back({ tensors[i], data[i], bytes[i] });
                    tsg::h3_upload_weights(static_cast<const char*>(context), spans);
                };
                std::int64_t bytes0 = 0, bytes1 = 0;
                double seconds0 = 0.0, seconds1 = 0.0;
                const int held0 = tsg::int8_rot_census(bytes0, seconds0);
                std::vector<char> made(batch.size(), 0);
                host_read_barrier();
                tsg::int8_rot_make_batch(g_backend, batch.data(), batch.size(), upload,
                                         const_cast<char*>(tag != nullptr ? tag : "graph builder/preload"), made.data());
                int n = 0;
                for (std::size_t i = 0; i < batch.size(); i++)
                    if (made[i]) { formed[static_cast<std::size_t>(index[i])] = 1; n++; }
                if (rotated != nullptr) *rotated = n;
                const int held1 = tsg::int8_rot_census(bytes1, seconds1);
                if (held1 > held0)
                    std::fprintf(stderr, "[diffusion-products] int8: %d projections held as rotated INT8 rows (%.2f GiB), made in %.2f s\n",
                                 held1 - held0, static_cast<double>(bytes1 - bytes0) / (1024.0 * 1024.0 * 1024.0), seconds1 - seconds0);
            }
        }
        ggml_init_params params{};
        params.mem_size = ggml_tensor_overhead() * static_cast<std::size_t>(count) + 1024;
        params.no_alloc = true;
        ContextHandle ctx(ggml_init(params));
        if (ctx.value == nullptr) throw std::runtime_error("graph builder: the weight preload's context could not be made");
        ggml_backend_dev_t dev = ggml_backend_get_device(g_backend);
        struct Binding { ggml_tensor* t; void* data; std::size_t bytes; };
        std::vector<Binding> uploads;
        // Device copies bound below and not yet written: invalidated if anything throws before the upload.
        tsg::PendingDeviceCopies pending;
        for (int i = 0; i < count; i++)
        {
            const TSGgmlPreloadWeight& w = items[i];
            if (formed[static_cast<std::size_t>(i)]) continue;
            if (w.data == nullptr || w.nd < 1 || w.nd > 4 || w.type < 0 || w.type >= GGML_TYPE_COUNT)
                throw std::runtime_error("graph builder: preload weight " + std::to_string(i) + " is not a weight");
            ggml_tensor* t = ggml_new_tensor(ctx.value, static_cast<ggml_type>(w.type), w.nd, w.ne);
            if (t == nullptr) throw std::runtime_error("graph builder: preload weight " + std::to_string(i) + " could not be made");
            const std::size_t bytes = ggml_nbytes(t);
            if (w.bytes < 0 || static_cast<std::size_t>(w.bytes) < bytes)
                throw std::runtime_error("graph builder: preload weight " + std::to_string(i) + " has fewer host bytes than its tensor");
            bool needs = false;
            if (!try_bind_cached_tensor(g_backend, dev, t, w.data, bytes, needs, GGML_BACKEND_BUFFER_USAGE_WEIGHTS)) continue;
            if (needs) { uploads.push_back({ t, w.data, bytes }); pending.add(w.data); }
        }
        host_read_barrier();
        tsg::h3_upload_weights(tag != nullptr ? tag : "graph builder/preload", uploads);
        pending.commit();
#if defined(TSG_GGML_USE_CUDA)
        // The int8 and FP8 routes keep what they derive from a weight by its device address (as a graph's fresh weights do).
        for (const Binding& u : uploads)
            if (u.bytes >= 4096)
            {
                tsg_cuda_q4k_gemm_forget_weights();
                tsg_cuda_f16_gemm_forget_weights();
                break;
            }
#endif
#if defined(TSG_GGML_USE_METAL)
        for (const Binding& u : uploads)
            if (u.bytes >= 4096)
            {
                tsg::metal_wide_int8_forget();
                break;
            }
#endif
        if (uploaded != nullptr) *uploaded = static_cast<int>(uploads.size());
        clear_last_error();
        return 1;
    }
    catch (const std::exception& ex)
    {
        set_last_error(ex.what());
        return 0;
    }
}

TSG_EXPORT int TSGgml_GraphPreloadWeights(const TSGgmlPreloadWeight* items, int count, const char* tag, int* uploaded)
{
    return preload_weights(items, count, tag, uploaded, -1, nullptr);
}

// TSGgml_GraphPreloadWeights for a wide program's projections (see preload_weights): `flags` is the program's routes' flag
// word (TSGgml_GraphWideTokenRoutes; 0: MiniMax-H3's routes).
TSG_EXPORT int TSGgml_GraphPreloadWideWeights(const TSGgmlPreloadWeight* items, int count, const char* tag, int flags, int* uploaded,
                                              int* rotated)
{
    return preload_weights(items, count, tag, uploaded, flags < 0 ? 0 : flags, rotated);
}

/// The device bytes a wide program's projection [k, n] of ggml `type` (host bytes `data`; `flags` its routes' flag word)
/// takes in the rotated INT8 form on the initialized backend, or 0 where it is held as stored: what a residency plan counts
/// for it instead of its stored bytes.
TSG_EXPORT std::int64_t TSGgml_Int8RotFormBytes(const void* data, int type, std::int64_t k, std::int64_t n, int flags)
{
    if (g_backend == nullptr || k <= 0 || n <= 0) return 0;
    tsg::Int8RotSource source;
    bool published = false;
    if (!int8rot_weight(g_backend, data, type, k, n, flags < 0 ? 0 : flags, source, published)) return 0;
    return (k * n + 63) / 64 * 64 + n * 4;
}

/// Whether the initialized backend has the rotated INT8 form's kernels (tsg_int8_rot.h): ggml_cuda on sm_80 or newer,
/// ggml_metal where the Metal 4 tensor API runs, the CPU backend's reference.
TSG_EXPORT int TSGgml_Int8RotAvailable()
{
    return g_backend != nullptr && tsg::int8_rot_available(g_backend) ? 1 : 0;
}

/// Published rotated INT8 rows (tsg::int8_rot_register_codes): `codes` [N, K] int8, the host bytes an I8 weight leaf binds,
/// with a scale a row and the rotation's block. 1, or 0 for bad arguments.
TSG_EXPORT int TSGgml_Int8RotRegisterCodes(const void* codes, const float* scales, int group, std::int64_t k, std::int64_t n)
{
    if (codes == nullptr || scales == nullptr || k <= 0 || n <= 0 || (group != 1 && group != 4 && group != 16 && group != 64 && group != 256)
        || k % group != 0)
    {
        set_last_error("int8 rows: bad registration (codes, scales, a block of 1, 4, 16, 64 or 256 that divides K)");
        return 0;
    }
    tsg::int8_rot_register_codes(codes, scales, group, k, n);
    return 1;
}

TSG_EXPORT void TSGgml_Int8RotUnregisterCodes(const void* codes)
{
    tsg::int8_rot_unregister_codes(codes);
}

// Run the graph: build and bind it on the first run, then upload this run's inputs (and the
// leaves living in compute memory), compute, download the outputs and write back any STATE
// leaf that lives in compute memory. `inputs`/`input_data`/`input_bytes` name per-run values
// for INPUT leaves (or replace a leaf's host pointer for this run when it lives in compute memory).
namespace
{
#if defined(TSG_GGML_USE_METAL)
    void fill_causal_mask_rows(std::uint16_t* dest, std::size_t width, std::size_t first, std::size_t count, const CausalMask& mask)
    {
        const std::size_t floor = std::min(static_cast<std::size_t>(mask.floor), width);
        for (std::size_t i = 0; i < count; i++, dest += width)
        {
            const std::size_t open = (static_cast<std::size_t>(mask.start) + first + i + 1) / mask.block_size;
            const std::size_t end = std::clamp(open, floor, width);
            std::fill_n(dest, floor, std::uint16_t(0xfc00));
            std::fill(dest + floor, dest + end, std::uint16_t(0));
            std::fill(dest + end, dest + width, std::uint16_t(0xfc00));
        }
    }

    void upload_metal_causal_mask(ggml_backend_t backend, const CausalMask& mask)
    {
        static std::atomic<bool> device_failed{false};
        const char* option = std::getenv("TS_GGML_METAL_CAUSAL_MASK_DEVICE");
        if (!device_failed && (option == nullptr || std::strcmp(option, "0") != 0))
        {
            if (tsm::causal_mask_encode(backend, mask.tensor, mask.start, mask.floor, mask.block_size)) return;
            if (!device_failed.exchange(true))
                std::fprintf(stderr, "[Metal] Causal mask kernel unavailable. Filling subsequent masks on the host.\n");
            clear_last_error();
        }

        const std::size_t width = mask.tensor->ne[0], rows = mask.tensor->ne[1];
        if (ggml_backend_buffer_is_host(mask.tensor->buffer))
        {
            fill_causal_mask_rows(static_cast<std::uint16_t*>(mask.tensor->data), width, 0, rows, mask);
            return;
        }
        const std::size_t row_bytes = width * sizeof(std::uint16_t);
        const std::size_t batch = std::min(rows, std::max<std::size_t>(1, (1 << 20) / row_bytes));
        std::vector<std::uint16_t> host(width * batch);
        for (std::size_t first = 0; first < rows; first += batch)
        {
            const std::size_t count = std::min(batch, rows - first);
            fill_causal_mask_rows(host.data(), width, first, count, mask);
            ggml_backend_tensor_set(mask.tensor, host.data(), first * row_bytes, count * row_bytes);
        }
    }
#endif

    // Late inputs so far (TSGgml_GraphLateInputCounters): sent while their graph ran, and waited for before it. And the fewest
    // nodes a graph had ahead of the first that reads such an input: what the device has to do until the input is there.
    std::atomic<long long> g_late_inputs_landed{ 0 }, g_late_inputs_waited{ 0 };
    std::atomic<int> g_late_inputs_nodes_ahead{ INT_MAX };
    void note_nodes_ahead(int nodes)
    {
        int fewest = g_late_inputs_nodes_ahead.load(std::memory_order_relaxed);
        while (nodes < fewest && !g_late_inputs_nodes_ahead.compare_exchange_weak(fewest, nodes, std::memory_order_relaxed)) { }
    }

    // The first node of the graph that reads input `t` (its node count: none does).
    int first_reader(TsgGraph* g, const ggml_tensor* t)
    {
        const auto known = g->late_node.find(t);
        if (known != g->late_node.end()) return known->second;
        const int nodes = ggml_graph_n_nodes(g->graph);
        int at = 0;
        for (; at < nodes; ++at)
        {
            const ggml_tensor* node = ggml_graph_node(g->graph, at);
            if (node->view_src == t || std::any_of(std::begin(node->src), std::end(node->src),
                    [t](const ggml_tensor* s) { return s != nullptr && (s == t || s->view_src == t); }))
                break;
        }
        return g->late_node[t] = at;
    }

    // Leaves living in compute memory are uploaded every run, weights included: the allocator may reuse an input's
    // memory after its last use within the graph. A leaf nothing in the graph reads (the trace may emit more than the
    // outputs and effects need) has no memory. Then the step's inputs.
    // A packed input's bytes go to the graph's pinned block (pack_run_inputs), sent after the others in one copy.
    // An input still being read (g->late) is waited for, or with `landing` left to the run where its place in the pinned
    // block (ggml_cuda) or its own memory (ggml_metal) lets it be written later: the entries say where the graph first
    // reads each.
    void upload_run_inputs(TsgGraph* g, const int* inputs, void* const* input_data, const std::int64_t* input_bytes, int ninputs,
                           std::vector<tsg::HostMoeLateInput>* landing = nullptr)
    {
        const std::vector<std::pair<ggml_tensor*, void*>> late = std::move(g->late);
        g->late.clear();
        auto stage = [g](const ggml_tensor* t) -> std::uint8_t*
        {
            if (g->packed.empty()) return nullptr;
            auto it = g->packed.find(t);
            return it == g->packed.end() ? nullptr : g->packed_stage + it->second;
        };
        for (const Leaf& leaf : g->leaves)
            if (leaf.uploaded && leaf.data != nullptr && leaf.tensor->buffer != nullptr)
            {
                if (std::uint8_t* at = stage(leaf.tensor)) std::memcpy(at, resolve_upload_source(leaf.data), leaf.bytes);
                else ggml_backend_tensor_set(leaf.tensor, resolve_upload_source(leaf.data), 0, leaf.bytes);
            }
        std::vector<std::pair<ggml_tensor*, void*>> on_device;
        for (int i = 0; i < ninputs; i++)
        {
            ggml_tensor* t = node_at(g, inputs[i]);
            const std::size_t n = std::min(static_cast<std::size_t>(input_bytes[i]), ggml_nbytes(t));
            if (n == 0 || t->buffer == nullptr) continue;
            const void* source = input_data[i];
            const auto reading = std::find_if(late.begin(), late.end(), [t](const auto& l) { return l.first == t; });
            if (reading != late.end())
            {
                std::uint8_t* at = stage(t);
#if defined(TSG_GGML_USE_METAL)
                if (landing != nullptr && g_backend_type == BACKEND_TYPE_METAL && tsg::metal_host_visible(t))
                {
                    // Nothing else lies in the leaf's memory before its first reader (the allocator places inputs first).
                    const int reader = first_reader(g, t);
                    note_nodes_ahead(reader);
                    landing->push_back({ reader, [t, n, read = reading->second]() {
                        const tsg::HostTableRowsRead rows = tsg::host_table_rows_wait(read);
                        if (rows.data == nullptr || rows.count * sizeof(float) < n) return false;
                        ggml_backend_tensor_set(t, rows.data, 0, n);
                        g_late_inputs_landed.fetch_add(1, std::memory_order_relaxed);
                        return true;
                    } });
                    continue;
                }
#endif
                if (landing != nullptr && at != nullptr && g->packed_stage_pageable.empty())
                {
                    // The block's copy, queued below, takes whatever these bytes hold by then: the rows' own follows it on the stream.
                    const int reader = first_reader(g, t);
                    note_nodes_ahead(reader);
                    landing->push_back({ reader, [g, t, at, n, read = reading->second]() {
                        const tsg::HostTableRowsRead rows = tsg::host_table_rows_wait(read);
                        if (rows.data == nullptr) return false;
                        const std::size_t bytes = std::min(n, rows.count * sizeof(float));
                        std::memcpy(at, rows.data, bytes);
                        ggml_backend_tensor_set_async(graph_backend(g), t, at, 0, bytes);
                        g_late_inputs_landed.fetch_add(1, std::memory_order_relaxed);
                        return true;
                    } });
                    continue;
                }
                const tsg::HostTableRowsRead rows = tsg::host_table_rows_wait(reading->second);
                if (rows.data == nullptr || rows.count * sizeof(float) < n)
                    throw std::runtime_error("graph builder: an input's rows were not read: " + g_last_error);
                g_late_inputs_waited.fetch_add(1, std::memory_order_relaxed);
                source = rows.data;
            }
            else if (source == nullptr) continue;
#if defined(TSG_GGML_USE_CUDA)
            if (g_backend_type == BACKEND_TYPE_CUDA)
                if (void* rows = device_rows_for(input_data[i]))
                {
                    on_device.emplace_back(t, rows);
                    continue;
                }
#endif
            // ggml_vulkan's handed rows are host memory of their own (the managed bytes naming them hold nothing).
            std::size_t count = n;
            if (g_backend_type == BACKEND_TYPE_VULKAN)
                if (const auto* rows = static_cast<const HostRows*>(device_rows_for(input_data[i])))
                {
                    source = rows->data.get();
                    count = std::min(n, rows->bytes);
                }
            if (std::uint8_t* at = stage(t)) std::memcpy(at, source, count);
            else ggml_backend_tensor_set(t, source, 0, count);
        }
        // The segment tables served regions read on the host: this run's values (a weight's were read at build).
        for (const auto& h : g->host_segments)
        {
            const Leaf* leaf = nullptr;
            for (const Leaf& l : g->leaves)
                if (l.tensor == h->leaf) leaf = &l;
            if (leaf == nullptr || leaf->role != LEAF_INPUT) continue;
            bool given = false;
            for (int i = 0; i < ninputs && !given; i++)
            {
                if (g->nodes[static_cast<std::size_t>(inputs[i])] != h->leaf) continue;
                std::string why;
                if (!fill_segments(*h, input_data[i], static_cast<std::size_t>(input_bytes[i]), why))
                    throw std::runtime_error("graph builder: a served region's segment table is not one it can run: " + why);
                given = true;
            }
            if (!given && !h->filled)
                throw std::runtime_error("graph builder: a served region's segment table input was not given");
        }
        if (g->packed_span != nullptr)
        {
            // On CUDA the copy is queued on the stream the graph runs on, ahead of it; the block is written again only at a
            // later run, after this one's end synchronized the device (a graph that replays always does).
            if (g_backend_type == BACKEND_TYPE_CUDA && g->packed_stage_pageable.empty())
                ggml_backend_tensor_set_async(graph_backend(g), g->packed_span, g->packed_stage, 0, ggml_nbytes(g->packed_span));
            else
                ggml_backend_tensor_set(g->packed_span, g->packed_stage, 0, ggml_nbytes(g->packed_span));
        }
#if defined(TSG_GGML_USE_CUDA)
        // Handed rows after the staged block (which also spans their leaves), on the graph's stream behind their copy.
        for (const auto& [t, rows] : on_device)
            if (!tsg_cuda_rows_bind(rows, graph_backend(g), t))
                throw std::runtime_error("graph builder: handed rows are not on this graph's device");
        for (const CausalMask& mask : g->causal_masks)
        {
            // A consumer lowered away (for example sparse QSA's dense mask) leaves no allocated tensor to fill.
            if (mask.tensor->buffer == nullptr) continue;
            if (!tsg_cuda_fill_graph_causal_mask_f16(graph_backend(g), mask.tensor, mask.start, mask.floor, mask.block_size))
            {
                sync_backend(graph_backend(g));
                throw std::runtime_error("graph builder: cannot fill a CUDA causal mask");
            }
        }
#endif
#if defined(TSG_GGML_USE_METAL)
        if (g_backend_type == BACKEND_TYPE_METAL)
            for (const CausalMask& mask : g->causal_masks)
            {
                if (mask.tensor->buffer == nullptr) continue;
                upload_metal_causal_mask(graph_backend(g), mask);
            }
#endif
    }
}

TSG_EXPORT int TSGgml_GraphMetalCausalMasksSupported()
{
#if defined(TSG_GGML_USE_METAL)
    return 1;
#else
    return 0;
#endif
}

// Structural F16 inputs, six ints each: node, width, rows, start, floor, tokens per key.
TSG_EXPORT int TSGgml_GraphCausalMasks(void* handle, const int* specs, int count)
{
    auto* g = static_cast<TsgGraph*>(handle);
    try
    {
        if (g == nullptr || count < 0 || (count > 0 && specs == nullptr))
            throw std::runtime_error("graph builder: invalid causal mask descriptors");
        g->causal_masks.clear();
        for (const auto& pair : g->causal_readers) pair.second->i2 = 0;
        if (count == 0) return 1;
#if defined(TSG_GGML_USE_CUDA) || defined(TSG_GGML_USE_METAL)
        bool supported = false;
#if defined(TSG_GGML_USE_CUDA)
        supported |= g_backend_type == BACKEND_TYPE_CUDA;
#endif
#if defined(TSG_GGML_USE_METAL)
        supported |= g_backend_type == BACKEND_TYPE_METAL;
#endif
        if (supported && static_cast<std::size_t>(count) <= g->leaves.size())
        {
            for (int i = 0; i < count; i++, specs += 6)
            {
                ggml_tensor* t = node_at(g, specs[0]);
                const Leaf* leaf = leaf_of(g, t);
                const int block_size = specs[5];
                if (leaf == nullptr || leaf->role != LEAF_INPUT || leaf->host_only || leaf->data != nullptr
                    || t->type != GGML_TYPE_F16 || !ggml_is_contiguous(t) || t->ne[2] != 1 || t->ne[3] != 1
                    || specs[1] < 1 || specs[2] < 1 || t->ne[0] != specs[1] || t->ne[1] != specs[2]
                    || specs[3] < 0 || specs[4] < 0 || block_size < 1)
                    throw std::runtime_error("graph builder: invalid structural causal mask input");
                g->causal_masks.push_back({ t, specs[3], specs[4], block_size });
            }
            for (const CausalMask& mask : g->causal_masks)
                for (const auto& [tensor, desc] : g->causal_readers)
                    if (mask.tensor == tensor)
                    {
                        desc->i0 = mask.start;
                        desc->i1 = mask.floor;
                        desc->i2 = mask.block_size;
                    }
            return 1;
        }
#endif
        throw std::runtime_error("graph builder: structural causal masks require GGML CUDA or Metal");
    }
    catch (const std::exception& ex)
    {
        if (g != nullptr) g->causal_masks.clear();
        set_last_error(ex.what());
        return 0;
    }
}

namespace
{
    // Open TSGgml_GraphOverlapSteps scopes: while any is open, a one-shot graph whose run hands the host nothing (no output
    // to download, no state leaf to write back, no host-expert pause) returns once its work is queued, marked as pending GPU
    // work like Metal's lazy sync (g_pending_gpu_work): every host read, buffer release and upload drains it first
    // (host_read_barrier), the next graph's run among them. The host then traces and builds the next prompt step while the
    // device runs this one, as llama.cpp's scheduler overlaps a prompt's ubatches.
    std::atomic<int> g_overlap_steps{0};
}

// Open (open != 0) or close an overlapped-steps scope; closing the last one drains the pending work.
TSG_EXPORT void TSGgml_GraphOverlapSteps(int open)
{
    if (open != 0)
    {
        g_overlap_steps.fetch_add(1, std::memory_order_acq_rel);
        return;
    }
    if (g_overlap_steps.fetch_sub(1, std::memory_order_acq_rel) <= 1)
    {
        g_overlap_steps.store(0, std::memory_order_release);
        host_read_barrier();
    }
}

// The next run's inputs `nodes` take the rows of the TSGgml_HostTableRowsBegin handles `reads` instead of the bytes the run
// names for them: on ggml_cuda a graph that pauses for host experts, and on ggml_metal one that holds nodes of TensorSharp's own,
// starts without them, and lands each right before the first node that reads it; elsewhere the run waits for them before it
// starts. The handles outlive the run.
TSG_EXPORT int TSGgml_GraphLateInputs(void* handle, const int* nodes, void* const* reads, int count)
{
    auto* g = static_cast<TsgGraph*>(handle);
    try
    {
        if (g == nullptr || count < 0 || (count > 0 && (nodes == nullptr || reads == nullptr)))
            throw std::runtime_error("graph builder: invalid late inputs");
        g->late.clear();
        for (int i = 0; i < count; i++)
        {
            ggml_tensor* t = node_at(g, nodes[i]);
            const Leaf* leaf = leaf_of(g, t);
            if (leaf == nullptr || leaf->role != LEAF_INPUT || leaf->host_only || t->type != GGML_TYPE_F32 || reads[i] == nullptr)
                throw std::runtime_error("graph builder: a late input is not an F32 input of the graph");
            g->late.emplace_back(t, reads[i]);
        }
        return 1;
    }
    catch (const std::exception& ex)
    {
        if (g != nullptr) g->late.clear();
        set_last_error(ex.what());
        return 0;
    }
}

// Tests: inputs sent while their graph ran, and inputs waited for before it.
TSG_EXPORT void TSGgml_GraphLateInputCounters(long long* counters2)
{
    counters2[0] = g_late_inputs_landed.load(std::memory_order_relaxed);
    counters2[1] = g_late_inputs_waited.load(std::memory_order_relaxed);
}

// Tests: the fewest nodes a graph had ahead of the first reader of an input sent while it ran, since the last call (INT_MAX: none).
TSG_EXPORT int TSGgml_GraphLateInputNodesAhead() { return g_late_inputs_nodes_ahead.exchange(INT_MAX, std::memory_order_relaxed); }

namespace
{
    std::atomic<long long> g_queued_runs{ 0 }, g_runs_behind_queued{ 0 }, g_runs_ahead_of_held{ 0 };

    // The run reads and writes device state alone: no input or other leaf to upload, nothing to read back.
    bool runs_on_state_alone(const TsgGraph* g, int ninputs)
    {
        return ninputs == 0 && g->replayable && g->outputs.empty() && g->host_moe.empty() && g->late.empty()
            && std::none_of(g->leaves.begin(), g->leaves.end(), [](const Leaf& l) { return l.uploaded && l.data != nullptr && l.tensor->buffer != nullptr; });
    }

    // The graph may be given its inputs while work on device state alone still runs ahead of it: that work (a recurrent
    // commit's own graph, new states being zeroed) never touches the compute memory they go into, no state's host bytes are among
    // them, and the graph runs in ggml_metal's stream, whose event starts it when that work has ended.
    bool may_run_behind_queued(const TsgGraph* g)
    {
        return g_backend_type == BACKEND_TYPE_METAL && !g->async_pending && g->owned_nodes > 0 && g->host_moe.empty()
            && g->dit_regions == 0 && !g->wide_token_products && g->fast_convs == 0
            && std::none_of(g->leaves.begin(), g->leaves.end(), [](const Leaf& l) { return l.role == LEAF_STATE && l.uploaded; });
    }

    // The graph reads and writes none of the state that device work left queued is on (tsg::mark_pending_device_work): the draft
    // of a verify window behind the commit of the window before it.
    bool needs_no_queued_state(const TsgGraph* g)
    {
        std::vector<tsg::HostRange> states;
        for (const Leaf& leaf : g->leaves)
            if (leaf.role == LEAF_STATE && leaf.data != nullptr) states.push_back({ leaf.data, leaf.bytes });
        return !tsg::device_work_pending_on(states);
    }

    // Whether the first graph behind the last commit left queued (g_commit_judged: it came) was such a one. The next commit is then
    // held back for one to go ahead of it (tsg::StreamPlace); behind windows that a prompt lookup proposes the verify graph comes
    // next, which needs it at once.
    std::atomic<bool> g_hold_commits{ true }, g_commit_judged{ true };
}

// `queue`: a graph on device state alone (runs_on_state_alone) may return with its work submitted, not done (ggml_metal's
// stream): the next graph runs behind it, and any host access to device state drains it first (mark_pending_device_work).
static int graph_run(TsgGraph* g, const int* inputs, void* const* input_data, const std::int64_t* input_bytes, int ninputs, bool queue)
{
    if (g == nullptr) { set_last_error("graph builder: no graph."); return 0; }
    // Late inputs are this run's alone, whatever becomes of it.
    struct LateScope { TsgGraph* g; ~LateScope() { g->late.clear(); } } late_scope{ g };
    try
    {
        ScopedRank scope(g->rank);
        if (!ensure_backend()) return 0;
        if (!g->built && !build(g)) return 0;
        if (g->runs > 0 && !g->replayable)
        {
            set_last_error("graph builder: a one-shot graph cannot run twice.");
            return 0;
        }
        if (g->runs < kCudaCheckedRuns && !cuda_run_has_room()) return 0;
        if (g->runs == 0) prepare_result_stage(g);
        g->runs++;

        // Device work queued by earlier calls may still read or write these host buffers.
        bool ahead = false;
        if (g_pending_gpu_work.host_bytes_pending() || !may_run_behind_queued(g)) host_read_barrier();
        else if (!g_pending_gpu_work.idle())
        {
#if defined(TSG_GGML_USE_METAL)
            if (g_backend_type == BACKEND_TYPE_METAL && !queue && !g_commit_judged.exchange(true))
            {
                // (Another thread's drain forgets those states before it waits for them; it says so until it has.)
                const bool apart = needs_no_queued_state(g) && !g_pending_gpu_work.host_bytes_pending();
                g_hold_commits.store(apart, std::memory_order_relaxed);
                ahead = apart && tsg::metal_stream_held();
            }
            if (g_backend_type == BACKEND_TYPE_METAL && !ahead) tsg::metal_stream_release();   // it may as well run while this graph is given its inputs
#endif
            (ahead ? g_runs_ahead_of_held : g_runs_behind_queued).fetch_add(1, std::memory_order_relaxed);
        }
        if (g->async_pending)
        {
#if defined(TSG_GGML_USE_CUDA)
            if (g_backend_type == BACKEND_TYPE_CUDA) tsg_cuda_fence_wait(g->upload_fence);
            else
#endif
                sync_backend(graph_backend(g));
            g->async_pending = false;
        }
#if defined(TSG_GGML_USE_CUDA)
        // A one-shot graph's inputs go into the device's shared compute memory: queued work still in it lands first.
        if (g_backend_type == BACKEND_TYPE_CUDA && !g->replayable) tsg_cuda_oneshot_wait(graph_backend(g));
#endif
        std::vector<tsg::HostMoeLateInput> late;
        const bool late_in_segments = !g->host_moe.empty() && g_backend_type == BACKEND_TYPE_CUDA;
        const bool late_in_stream = g_backend_type == BACKEND_TYPE_METAL && g->owned_nodes > 0 && g->host_moe.empty() && g->dit_regions == 0
            && !g->wide_token_products && g->fast_convs == 0;
        queue = queue && late_in_stream && runs_on_state_alone(g, ninputs);
        upload_run_inputs(g, inputs, input_data, input_bytes, ninputs, late_in_segments || late_in_stream ? &late : nullptr);
        std::sort(late.begin(), late.end(), [](const auto& a, const auto& b) { return a.node < b.node; });
        clear_last_error();   // what stands there afterwards is why a late input did not land, or what a node of TensorSharp's own could not do
        if (g_backend_type == BACKEND_TYPE_CPU) tsg::cpu_pools_select(g_backend, g->product_rows);
        // Its computes (segments, profiled nodes) keep that pool (tsg::compute_graph would pick one per segment).
        tsg::CpuGraphRuntimeScope runtime;

        // Enqueue the graph and the downloads back to back, then synchronize once (as llama.cpp's
        // scheduler does): a synchronous compute followed by a download is a second command-buffer
        // round trip per step. The run is complete when this returns.
        ggml_status status = GGML_STATUS_SUCCESS;
        // ggml_metal's stream ends without a wait (run_owned_offload): the one wait below covers the graph and its result
        // reads, and the stream then answers for its command buffers. Any other way out waits for them first.
        struct StreamQueued
        {
            bool on = false;
            bool answer()
            {
                if (!on) return true;
                on = false;
#if defined(TSG_GGML_USE_METAL)
                if (!tsg::metal_stream_wait())
                {
                    stream_failed();
                    return false;
                }
#endif
                return true;
            }
            ~StreamQueued() { answer(); }
        } stream_queued;
#if defined(TSG_GGML_USE_CUDA)
        static const bool capture_whole = []() { const char* e = std::getenv("TS_INKLING_CAPTURE"); return e == nullptr || std::strcmp(e, "0") != 0; }();
        const bool prefer_whole_decode = g->prefer_whole_cuda_replay && capture_whole && g->replayable
            && g_backend_type == BACKEND_TYPE_CUDA && !tsg::multi_device_live()
            && g->tp_partials.empty() && !g->wide_token_products && g->fast_convs == 0 && !graph_node_profile_enabled();
#endif
        if (!g->host_moe.empty() && g->dit_regions > 0)
        {
            set_last_error("graph builder: a graph with host-expert pauses runs no DiT offload nodes.");
            return 0;
        }
        // TensorSharp's own graph ops off the CPU backend run between the graph's stretches (or on the fused-op backend):
        // the DiT offload and the platform convolutions split the graph their own way, and so do the host-expert pauses
        // but on ggml_cuda, whose segments then run on the fused-op backend (below).
        ggml_backend_t segments_backend = graph_backend(g);
#if defined(TSG_GGML_USE_CUDA)
        // So do a graph's fused nodes (a QSA model's selecting prompt chunk, Inkling 2's kernels): ggml-cuda alone cannot
        // execute them and aborts on the first one ("op not supported ... (CUSTOM)").
        if ((g->owned_nodes > 0 || g->inkling_nodes > 0) && g_backend_type == BACKEND_TYPE_CUDA && !g->host_moe.empty())
            if (ggml_backend_t fused = inkling_backend())
                segments_backend = fused;
#endif
        // On ggml_metal and ggml_vulkan the host-expert segments run the graph's own nodes the way a graph without pauses runs
        // them (owned_offload): TensorSharp's Metal kernels queued between a slice's stretches, the host's code on ggml_vulkan.
        const bool owned_in_segments = g->owned_nodes > 0 && !g->host_moe.empty() && segments_backend == graph_backend(g)
            && (g_backend_type == BACKEND_TYPE_METAL || g_backend_type == BACKEND_TYPE_VULKAN);
        if (g->owned_nodes > 0 && g_backend_type != BACKEND_TYPE_CPU
            && ((!g->host_moe.empty() && segments_backend == graph_backend(g) && !owned_in_segments) || g->dit_regions > 0
                || g->fast_convs > 0))
        {
            set_last_error("graph builder: QuantRound and PoolMax1d nodes do not run in a graph with DiT offload nodes or platform "
                           "convolutions off the CPU backend, nor beside host-expert pauses off ggml_cuda, ggml_metal and ggml_vulkan.");
            return 0;
        }
        if (!g->host_moe.empty())
        {
            // Accelerator segments and host-expert pauses in turn (the outputs are read below). On ggml_cuda a graph with
            // TensorSharp's own nodes runs its segments on the fused-op backend, which launches those nodes and hands the
            // rest to ggml-cuda as views, on the stream the pauses wait for; on ggml_metal and ggml_vulkan each slice runs
            // them through the owned-node offload.
            const tsg::NodeOffload offload = owned_in_segments ? owned_offload(segments_backend) : tsg::NodeOffload{};
            if (!tsg::host_moe_execute_segments(g->graph, g->host_moe, g->seg_end, "graph builder", segments_backend,
                                                owned_in_segments ? &offload : nullptr, &late))
            {
                // What the failed slice had recorded names buffers that the next graph may not have.
                if (offload.finish != nullptr) offload.finish(offload.ctx);
                sync_backend(segments_backend);
                return 0;
            }
        }
        else if (g->dit_regions > 0 || (g->wide_token_products && g_backend_type == BACKEND_TYPE_CUDA)
#if defined(TSG_GGML_USE_METAL)
                 || (g->wide_token_products && g_backend_type == BACKEND_TYPE_METAL && tsg::metal_wide_int8_enabled(graph_backend(g)))
#endif
                )
        {
            // The DiT offload: its fused nodes, cuDNN attention and (wide programs) the cuBLAS/int8 products, between ggml
            // segments; profiled under TS_GGML_NODE_PROFILE as the H3 graphs are. Synchronous.
            const std::uint64_t errors_before = g_ggml_error_count.load(std::memory_order_acquire);
            status = tsg::dit_offload_compute(graph_backend(g), g->graph, "graph builder dit", g->wide_token_products,
                                              g->wide_routes.min_rows > 0 ? &g->wide_routes : nullptr);
            if (g_ggml_error_count.load(std::memory_order_acquire) != errors_before)
                g_backend_compute_failed.store(true, std::memory_order_release);
        }
#if defined(TSG_GGML_USE_CUDA)
        else if (g->inkling_nodes > 0 || (g->owned_nodes > 0 && g_backend_type == BACKEND_TYPE_CUDA)
                 || (prefer_whole_decode && g->replayable
                     && g_backend_type == BACKEND_TYPE_CUDA && inkling_backend() != nullptr))
        {
            // Inkling 2's fused nodes: the fused-op backend runs the graph's ordinary nodes on ggml-cuda as graph views and
            // launches the fused ones between them, all on one stream.
            const std::uint64_t errors_before = g_ggml_error_count.load(std::memory_order_acquire);
            // A replayable graph (a decode step) as one CUDA graph (TS_INKLING_CAPTURE=0 runs it as it is): the fused nodes split
            // it into many ggml-cuda runs, which the host takes longer to submit than the device to run.
            if (graph_node_profile_enabled())
                status = graph_compute_profiled(inkling_backend(), g->graph, g->replayable ? "graph builder decode" : "graph builder prefill");
            else if (tsg_inkling_event_profile_enabled() && !g->replayable)
                status = tsg_inkling_event_profile(inkling_backend(), graph_backend(g), g->graph);
            else if ((capture_whole || tsg_inkling_event_profile_enabled()) && g->replayable && !g->exact_products)
            {
                if (g->inkling_capture == nullptr) g->inkling_capture = tsg_inkling_capture_new();
                // TS_INKLING_CAPTURE_WARMUP: runs before the capture (default 0: a relaxed capture lets the first run size ggml-cuda's
                // pools, and a verify window of a new width or cache bucket ran two slow uncaptured runs before it was captured).
                static const int warmup = []() { const char* e = std::getenv("TS_INKLING_CAPTURE_WARMUP"); return e != nullptr ? std::atoi(e) : 0; }();
                // Warm a new decode binding once before capture so cold, single-use slot combinations never instantiate a graph.
                status = tsg_inkling_compute(g->inkling_capture, inkling_backend(), graph_backend(g), g->graph,
                                             prefer_whole_decode ? std::max(1, warmup) : warmup);
            }
            else
                status = ggml_backend_graph_compute_async(inkling_backend(), g->graph);
            if (g_ggml_error_count.load(std::memory_order_acquire) != errors_before)
                g_backend_compute_failed.store(true, std::memory_order_release);
        }
#endif
        else if (g->fast_convs > 0)
        {
            // The convolutions on the platform's library, the stretches between them as ggml views; on ggml_metal queued
            // behind one another and waited for once (graph_compute_fast_conv's `queued`), complete when this returns
            // (and profiled under TS_GGML_NODE_PROFILE). The graph is on the process's backend (build_op checked).
            const std::uint64_t errors_before = g_ggml_error_count.load(std::memory_order_acquire);
            status = tsg::graph_compute_fast_conv(g->graph, "graph builder conv", /*queued*/ true);
            if (g_ggml_error_count.load(std::memory_order_acquire) != errors_before)
                g_backend_compute_failed.store(true, std::memory_order_release);
        }
        else if (g->owned_nodes > 0 && (g_backend_type == BACKEND_TYPE_METAL || g_backend_type == BACKEND_TYPE_VULKAN))
        {
            const std::uint64_t errors_before = g_ggml_error_count.load(std::memory_order_acquire);
            bool joins = false;
#if defined(TSG_GGML_USE_METAL)
            joins = step_joins(g);
#endif
            status = run_owned_offload(graph_backend(g), g->graph, g->replayable ? "graph builder decode" : "graph builder prefill",
                                       &stream_queued.on, &late, queue, ahead, joins);
            if (g_ggml_error_count.load(std::memory_order_acquire) != errors_before)
                g_backend_compute_failed.store(true, std::memory_order_release);
        }
        else if (graph_node_profile_enabled())
        {
            status = graph_compute_profiled(graph_backend(g), g->graph, g->replayable ? "graph builder decode" : "graph builder prefill");
        }
        else
        {
            const std::uint64_t errors_before = g_ggml_error_count.load(std::memory_order_acquire);
            status = ggml_backend_graph_compute_async(graph_backend(g), g->graph);
            if (g_ggml_error_count.load(std::memory_order_acquire) != errors_before)
                g_backend_compute_failed.store(true, std::memory_order_release);
        }
        if (status != GGML_STATUS_SUCCESS)
        {
            const std::string cause = g_last_error;   // what a node of TensorSharp's own could not do
            sync_backend(graph_backend(g));
            set_last_error("graph builder: backend graph execution failed" + (cause.empty() ? std::string(".") : ": " + cause));
            return 0;
        }
        bool host_results = false, kept = false;
        for (const Output& o : g->outputs) kept |= o.kept;
        std::size_t result_offset = 0;
        for_each_result(g, [&](const ggml_tensor* tensor, void* data, std::size_t bytes) {
            void* target = g->result_stage != nullptr ? g->result_stage + result_offset : data;
            ggml_backend_tensor_get_async(graph_backend(g), tensor, target, 0, bytes);
            result_offset += bytes;
            host_results = true;
        });
        for (const Leaf& leaf : g->leaves)
            if (downloads_state(leaf))
            {
                ggml_backend_tensor_get_async(graph_backend(g), leaf.tensor, leaf.data, 0, leaf.bytes);
                host_results = true;
            }
#if defined(TSG_GGML_USE_METAL)
        if (ahead) tsg::metal_stream_release();   // behind the reads of this graph's results, which the host waits for
#endif
#if defined(TSG_GGML_USE_CUDA)
        // A stage whose rows go on as kept outputs and that hands the host nothing else returns with its work queued: the next
        // stage's graph takes the rows on its device behind it (TSGgml_GraphHandOff), so the host launches it while this one runs.
        if (kept && !host_results && g_backend_type == BACKEND_TYPE_CUDA && g->host_moe.empty() && !graph_node_profile_enabled())
        {
            // The staged inputs' upload was queued ahead of the graph: its end is where the block may be written again.
            g->upload_fence = tsg_cuda_upload_fence(graph_backend(g), g->upload_fence);
            g->async_pending = true;
            if (!g->replayable) tsg_cuda_oneshot_mark(graph_backend(g));
            clear_last_error();
            return 1;
        }
#endif
        if (queue && !host_results && stream_queued.on)
        {
            stream_queued.on = false;   // the stream's next answer covers it
            std::vector<HostRange> states;
            for (const Leaf& leaf : g->leaves)
                if (leaf.role == LEAF_STATE && leaf.data != nullptr) states.push_back({ leaf.data, leaf.bytes });
            mark_pending_device_work(states);
            g_queued_runs.fetch_add(1, std::memory_order_relaxed);
            clear_last_error();
            return 1;
        }
        if (!host_results && !g->replayable && g->host_moe.empty() && !graph_node_profile_enabled()
            && g_overlap_steps.load(std::memory_order_acquire) > 0)
        {
            // Nothing for the host to read: the run returns with its work queued (TSGgml_GraphOverlapSteps).
            if (!stream_queued.answer()) return 0;
            mark_pending_gpu_work();
            clear_last_error();
            return 1;
        }
        sync_backend(graph_backend(g));
        if (!stream_queued.answer()) return 0;
        if (g->result_stage != nullptr)
        {
            result_offset = 0;
            for_each_result(g, [&](const ggml_tensor*, void* data, std::size_t bytes) {
                std::memcpy(data, g->result_stage + result_offset, bytes);
                result_offset += bytes;
            });
        }
        // What had been left queued ahead of this run ended with it: nobody has to ask for it again.
        if (g_backend_type == BACKEND_TYPE_METAL && !ahead && !g_pending_gpu_work.idle()) host_read_barrier();
        int_outputs_to_float(g);
        resolve_greedy_heads(g, false);
        clear_last_error();
        return 1;
    }
    catch (const std::exception& ex)
    {
        set_last_error(ex.what());
        return 0;
    }
}

TSG_EXPORT int TSGgml_GraphRun(void* handle, const int* inputs, void* const* input_data,
                               const std::int64_t* input_bytes, int ninputs)
{
    return graph_run(static_cast<TsgGraph*>(handle), inputs, input_data, input_bytes, ninputs, /*queue =*/ false);
}

// Run a graph without inputs or outputs (a recurrent state's commit), which may return with its work queued behind the
// device's (ggml_metal; elsewhere, and where the graph has host bytes to upload or read back, as TSGgml_GraphRun). A failure
// on the device is then the next graph's.
TSG_EXPORT int TSGgml_GraphRunQueued(void* handle)
{
    return graph_run(static_cast<TsgGraph*>(handle), nullptr, nullptr, nullptr, 0, /*queue =*/ true);
}

// One sequence's verify window on one gated delta-net or delta-product layer. The pointers are exact host cache keys; the state begins
// `state_offset` bytes into its buffer. `path`: where the rows it keeps begin in the call's paths, -1 where they are its first ones.
struct TsgDeltaNetWindow
{
    void *window, *state, *saved, *history;
    std::int64_t state_offset;
    std::int32_t rows, saved_rows, kept, path;
};

#if defined(TSG_GGML_USE_METAL)
namespace
{
    // The states that a command on them alone reads and writes (TSGgml_CommitDeltaNetWindows, TSGgml_CommitDeltaProductWindows).
    struct CommandStates
    {
        std::deque<ggml_tensor> memory;   // on the device
        std::vector<HostRange> used;      // and on the host: a command buffer keeps no reference, so whoever frees or reads one waits

        // `floats` F32 cells from `offset` bytes on of the state that the host knows by `key`; null where it has no copy on the device
        // that holds them. Under g_host_buffer_cache_mutex.
        ggml_tensor* cells(void* key, std::int64_t offset, std::int64_t floats)
        {
            constexpr std::int64_t kFloat = sizeof(float);
            const auto it = g_host_buffer_cache.find(key);
            if (it == g_host_buffer_cache.end() || it->second.mode != CachedBufferMode::DeviceCopy || it->second.buffer == nullptr
                || offset < 0 || offset % kFloat != 0 || floats <= 0
                || static_cast<std::uint64_t>(offset + floats * kFloat) > it->second.bytes)
                return nullptr;
            ggml_tensor& t = memory.emplace_back();
            t.type = GGML_TYPE_F32;
            t.ne[0] = floats;
            t.ne[1] = t.ne[2] = t.ne[3] = 1;
            t.nb[0] = kFloat;
            t.nb[1] = t.nb[2] = t.nb[3] = static_cast<std::size_t>(floats * kFloat);
            t.buffer = it->second.buffer;
            t.data = static_cast<char*>(cached_buffer_addr(it->second)) + offset;
            used.push_back({ key, it->second.bytes });
            return &t;
        }
    };

    // Runs such a command, whose kernels `encode` puts behind what is encoded: done when this returns (`wait`), or queued as
    // TSGgml_GraphRunQueued leaves a graph, and held back for a graph that needs none of the states to go ahead where one is likely to
    // come (g_hold_commits). 1, or -1 when it failed.
    int run_on_states(ggml_backend_t backend, const char* tag, const CommandStates& states, bool wait, const std::function<bool()>& encode)
    {
        const bool hold = !wait && g_hold_commits.load(std::memory_order_relaxed);
        const bool streamed = tsg::metal_stream_begin(backend, nullptr, tag, hold ? tsg::StreamPlace::Held : tsg::StreamPlace::InTurn),
                   queue = streamed && !wait;
        if (queue) tsg::metal_stream_delay();   // (tests)
        if (!streamed) host_read_barrier();
        bool ok = encode();
        tsg::metal_nodes_flush();
        if (streamed) ok = tsg::metal_stream_end(/*wait =*/ !queue, /*leave =*/ queue) && ok;
        ok = tsg::metal_nodes_finish() && ok;
        if (!ok)
        {
            stream_failed();
            return -1;
        }
        if (queue)
        {
            mark_pending_device_work(states.used);
            g_queued_runs.fetch_add(1, std::memory_order_relaxed);
            g_commit_judged.store(false);
        }
        clear_last_error();
        return 1;
    }
}
#endif

// The commit of verify windows that left their state for it (GraphFusion.DeltaNetStep), any number of sequences' on any layers of
// one shape, without a graph (ggml_metal, tsg_metal_gdn_step.h): each state and convolution window after the rows its window kept,
// and `copies` of other states (rows without gaps). Returns with the work queued as TSGgml_GraphRunQueued does, held back for a
// graph that needs none of it to go ahead where one is likely to come (g_hold_commits), or done (`wait`).
// 0: nothing was written, for a state without a copy on the device or a layer the kernels do not take: the caller's commit graph
// does it. -1: it failed.
TSG_EXPORT int TSGgml_CommitDeltaNetWindows(int dk, int key_heads, int dv, int value_heads, int taps, const TsgDeltaNetWindow* windows,
                                            int count, const TsgResidentF32Copy* copies, int ncopies, int wait)
{
#if defined(TSG_GGML_USE_METAL)
    constexpr std::int64_t kFloat = sizeof(float);
    ggml_backend_t backend = g_backend;
    if (backend == nullptr || g_backend_type != BACKEND_TYPE_METAL || windows == nullptr || count <= 0 || ncopies < 0
        || (ncopies > 0 && copies == nullptr) || !tsg::metal_gdn_step_available(backend)
        || !tsg::metal_gdn_step_takes(dk, dv, key_heads, value_heads, taps))
        return 0;
    try
    {
        CommandStates states;
        const auto resolve = [&](void* key, std::int64_t offset, std::int64_t floats, tsg_metal_gdn_cells& cells) {
            return (cells.leaf = states.cells(key, offset, floats)) != nullptr;
        };
        tsg_metal_gdn_step step;
        step.key_heads = key_heads;
        step.value_heads = value_heads;
        std::vector<tsg_metal_gdn_copy> moves;
        {
            std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
            const std::int64_t V = std::int64_t{ value_heads } * dv, channels = 2 * std::int64_t{ key_heads } * dk + V;
            for (int i = 0; i < count; i++)
            {
                const TsgDeltaNetWindow& w = windows[i];
                tsg_metal_gdn_layer& l = step.layers.emplace_back();
                if (!tsg::metal_gdn_step_takes_window(w.rows, w.saved_rows) || w.kept < 1 || w.kept > w.rows
                    || !resolve(w.window, 0, 3 * channels, l.window) || !resolve(w.state, w.state_offset, dk * V, l.state)
                    || !resolve(w.saved, 0, w.saved_rows * (channels + 2 * value_heads), l.saved) || !resolve(w.history, 0, (3 + w.rows) * channels, l.history))
                    return 0;
                l.rows = w.rows;
                l.saved_rows = w.saved_rows;
                l.kept = w.kept;
            }
            for (int i = 0; i < ncopies; i++)
            {
                const TsgResidentF32Copy& c = copies[i];
                tsg_metal_gdn_copy& m = moves.emplace_back();
                m.floats = c.row_bytes / kFloat * c.rows;
                if (c.rows < 1 || m.floats < 4 || m.floats % 4 != 0 || c.row_bytes % kFloat != 0
                    || (c.rows > 1 && (c.source_stride != c.row_bytes || c.target_stride != c.row_bytes))
                    || !resolve(c.source, c.source_offset, m.floats, m.from) || !resolve(c.target, c.target_offset, m.floats, m.to))
                    return 0;
            }
        }
        return run_on_states(backend, "delta-net commit", states, wait != 0, [&] { return tsg::metal_gdn_step_commit(backend, step, moves); });
    }
    catch (const std::exception& ex)
    {
        set_last_error(ex.what());
        return -1;
    }
#else
    (void) dk; (void) key_heads; (void) dv; (void) value_heads; (void) taps; (void) windows; (void) count; (void) copies; (void) ncopies; (void) wait;
    return 0;
#endif
}

// The same for windows over gated delta-product layers of one shape (GraphFusion.DeltaProduct, tsg_delta_product.h). `paths`: the rows
// that windows of branching proposals keep, each following the one before (TsgDeltaNetWindow::path).
TSG_EXPORT int TSGgml_CommitDeltaProductWindows(int dk, int dv, int heads, int updates, int taps, float key_eps, const TsgDeltaNetWindow* windows,
                                                int count, const std::int32_t* paths, int npaths, int wait)
{
#if defined(TSG_GGML_USE_METAL)
    ggml_backend_t backend = g_backend;
    if (backend == nullptr || g_backend_type != BACKEND_TYPE_METAL || windows == nullptr || count <= 0 || npaths < 0 || (npaths > 0 && paths == nullptr)
        || !tsg::metal_delta_product_available(backend) || !tsg::delta_product_takes(dk, dv, updates, taps, heads))
        return 0;
    try
    {
        CommandStates states;
        tsg_delta_product step;
        step.heads = heads;
        {
            std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
            const std::int64_t past = taps - 1, channels = std::int64_t{ heads } * (dk + std::int64_t{ updates } * (dk + dv));
            for (int i = 0; i < count; i++)
            {
                const TsgDeltaNetWindow& w = windows[i];
                if (w.kept < 1 || w.kept > w.rows || w.rows > w.saved_rows || w.rows > tsg::kDeltaProductWindow || (w.path >= 0 && w.path + w.kept > npaths))
                    return 0;
                for (int r = 0; w.path >= 0 && r < w.kept; r++)
                    if (paths[w.path + r] < 0 || paths[w.path + r] >= w.rows) throw std::runtime_error("graph builder: a window keeps a row that it does not have.");
                tsg_delta_product_sequence& l = step.sequences.emplace_back();
                l.window.leaf = states.cells(w.window, 0, past * channels);
                l.state.leaf = states.cells(w.state, w.state_offset, std::int64_t{ dk } * dv * heads);
                l.saved.leaf = states.cells(w.saved, 0, w.saved_rows * (channels + (1 + std::int64_t{ updates }) * heads));
                l.history.leaf = states.cells(w.history, 0, (past + w.rows) * channels);
                if (l.window.leaf == nullptr || l.state.leaf == nullptr || l.saved.leaf == nullptr || l.history.leaf == nullptr) return 0;
                l.rows = w.rows;
                l.saved_rows = w.saved_rows;
                l.kept = w.kept;
                l.path = w.path;
            }
        }
        const std::vector<std::int32_t> rows(paths, paths + npaths);
        return run_on_states(backend, "delta-product commit", states, wait != 0,
                             [&] { return tsg::metal_delta_product_commit(backend, step, key_eps, rows); });
    }
    catch (const std::exception& ex)
    {
        set_last_error(ex.what());
        return -1;
    }
#else
    (void) dk; (void) dv; (void) heads; (void) updates; (void) taps; (void) key_eps; (void) windows; (void) count; (void) paths; (void) npaths; (void) wait;
    return 0;
#endif
}

// Tests: runs that returned with their work queued, runs that started behind such work without waiting for it, and runs that went
// ahead of such work.
TSG_EXPORT void TSGgml_GraphQueuedRunCounters(long long* counters3)
{
    counters3[0] = g_queued_runs.load(std::memory_order_relaxed);
    counters3[1] = g_runs_behind_queued.load(std::memory_order_relaxed);
    counters3[2] = g_runs_ahead_of_held.load(std::memory_order_relaxed);
}

// Tests: the device waits this long before a queued run's work (0: not at all), so host code that misses the wait for it sees
// the state as it was.
TSG_EXPORT void TSGgml_GraphDelayQueuedRuns(int milliseconds)
{
#if defined(TSG_GGML_USE_METAL)
    tsg::metal_stream_delay_queued(milliseconds);
#else
    (void)milliseconds;
#endif
}

// A node of a built graph that a ranked run cannot execute, or null: one of the DiT offload's, or on a device any GGML_OP_CUSTOM
// node of a graph that does not go to the fused-op backend (`fused`). takes_dit_nodes keeps the emitters from making one in a
// rank's graph; this is the runner's own look, since ggml-cuda ends the process on such a node, and with it every other request.
static const ggml_tensor* node_no_rank_executes(const TsgGraph* g, bool fused)
{
    const int n = ggml_graph_n_nodes(g->graph);
    for (int i = 0; i < n; i++)
    {
        const ggml_tensor* node = ggml_graph_node(g->graph, i);
        if (node->op != GGML_OP_CUSTOM) continue;
        if (tsg::h3_fused_params(node).kind != tsg::H3_FUSED_NONE || (!fused && g_backend_type != BACKEND_TYPE_CPU)) return node;
    }
    return nullptr;
}

// One tensor-parallel step: graph r (built on rank r, of `nranks` ranks of the active tensor-parallel context) runs
// with its own inputs, all ranks segment by segment, each OP_ALLREDUCE partial summed in place across the ranks
// between segments (tsg::tp_execute_plans, on-device where the context has a collective). Every rank's outputs and
// state leaves are downloaded as TSGgml_GraphRun's are. `exact_f32`: reduce in F32 whatever the transport would
// round (upstream NCCL rounds large F32 sums to BF16).
static int graph_run_ranked(void* const* handles, int nranks, const int* const* inputs,
                            void* const* const* input_data, const std::int64_t* const* input_bytes,
                            const int* ninputs, int exact_f32, tsg::TpDistributedAllReduce cross_node, void* cross_node_user)
{
    if (handles == nullptr || nranks < 1 || nranks > TSG_MAX_DEVICES)
    {
        set_last_error("graph builder: a ranked run needs 1 to TSG_MAX_DEVICES graphs.");
        return 0;
    }
    try
    {
        std::vector<tsg::TpRankPlan> plans(static_cast<std::size_t>(nranks));
        std::vector<tsg::TpRankPlan*> plan_ptrs(static_cast<std::size_t>(nranks));
        host_read_barrier();
        // The group's first device: a tensor-parallel run spans the context's devices from 0, a whole-layer stage's of a
        // hybrid placement those from the stage's first.
        const int base = handles[0] != nullptr ? static_cast<TsgGraph*>(handles[0])->rank : 0;
        if (base < 0 || base + nranks > tsg::g_device_count.load(std::memory_order_acquire))
        {
            set_last_error("graph builder: a ranked run's graphs name devices outside the context.");
            return 0;
        }
        // Host-expert pauses run in a ranked run of whole-layer stages (below: each stage's graph on a thread of its own), in one
        // stage's graph at most: the host experts' staging and prefetch are the process's, one pass at a time. Or beside
        // tensor-parallel partials, where every rank's graph pauses at the same seams, each marked as a summed partial
        // (HostMoeSegment::tp_reduced): tsg::tp_execute_plans computes each seam once on the host from rank 0's inputs (the
        // router and the FFN input are replicated over the ranks) and rank 0 carries the result into the sum, the other ranks
        // zeros. No accelerator tier or read-ahead wait takes part there (each would be a rank's own).
        int host_moe_graphs = 0;
        for (int r = 0; r < nranks; r++)
            if (handles[r] != nullptr && !static_cast<TsgGraph*>(handles[r])->host_moe.empty()) host_moe_graphs++;
        const bool host_moe_stage = host_moe_graphs == 1 && nranks > 1 && g_backend_type == BACKEND_TYPE_CUDA && cross_node == nullptr;
        bool host_moe_ranks = host_moe_graphs == nranks && nranks > 1 && cross_node == nullptr;
        for (int r = 0; r < nranks && host_moe_ranks; r++)
        {
            const auto* g = static_cast<TsgGraph*>(handles[r]);
            host_moe_ranks = g->host_moe.size() == static_cast<TsgGraph*>(handles[0])->host_moe.size() && !g->tp_partials.empty();
            for (const tsg::HostMoeSegment& hm : g->host_moe)
                host_moe_ranks = host_moe_ranks && hm.tp_reduced != 0 && !hm.io_wait && hm.tsm_hot == nullptr;
        }
        for (int r = 0; r < nranks; r++)
        {
            auto* g = static_cast<TsgGraph*>(handles[r]);
            if (g == nullptr || g->rank != base + r || (!g->host_moe.empty() && !host_moe_stage && !host_moe_ranks) || g->dit_regions > 0)
            {
                set_last_error("graph builder: a ranked run takes the graphs of consecutive devices in rank order, without DiT offload "
                               "nodes, and host experts in one whole-layer stage's graph at most (ggml_cuda), or at the same summed "
                               "seams in every tensor-parallel rank's graph.");
                return 0;
            }
#if defined(TSG_GGML_USE_CUDA)
            if (g->uses_cuda_byte_lookup)
            {
                set_last_error("graph builder: CUDA ByteLookup requires the single-device fused graph runner.");
                return 0;
            }
#endif
            ScopedRank scope(g->rank);
            if (!ensure_backend()) return 0;
            if (!g->built && !build(g)) return 0;
            if (g->runs > 0 && !g->replayable)
            {
                set_last_error("graph builder: a one-shot graph cannot run twice.");
                return 0;
            }
            // A graph with fused nodes too, as TSGgml_GraphRun runs it: the batched delta-net decode of two or more sequences
            // (try_serve_gdn_decode) puts them in a tensor-parallel rank's graph and in a layer split's stage graphs, and
            // ggml-cuda alone aborts on the first one ("op not supported ... (CUSTOM)"). Only a CUDA build has fused nodes (and
            // TsgGraph::inkling_nodes), so every other build checks the owned nodes, as before.
            int fused_nodes = g->owned_nodes;
#if defined(TSG_GGML_USE_CUDA)
            fused_nodes += g->inkling_nodes;
#endif
            if (!g->ranked_checked)
            {
                if (const ggml_tensor* node = node_no_rank_executes(g, fused_nodes > 0))
                {
                    set_last_error(std::string("graph builder: a ranked run has no code for the node '") + node->name + "' in its graph "
                                   "(one of TensorSharp's own that only a run of that graph alone executes).");
                    return 0;
                }
                g->ranked_checked = true;
            }
            if (g->runs < kCudaCheckedRuns && !cuda_run_has_room()) return 0;
            g->runs++;
            // As TSGgml_GraphRun: work this graph left queued (its last run, a hand-off copy out of it) lands before its uploads.
            if (g->async_pending)
            {
#if defined(TSG_GGML_USE_CUDA)
                if (g_backend_type == BACKEND_TYPE_CUDA) tsg_cuda_fence_wait(g->upload_fence);
                else
#endif
                    sync_backend(graph_backend(g));
                g->async_pending = false;
            }
#if defined(TSG_GGML_USE_CUDA)
            if (g_backend_type == BACKEND_TYPE_CUDA && !g->replayable) tsg_cuda_oneshot_wait(graph_backend(g));
#endif
            upload_run_inputs(g, inputs[r], input_data[r], input_bytes[r], ninputs[r]);
            tsg::TpRankPlan& plan = plans[static_cast<std::size_t>(r)];
            plan.backend = graph_backend(g);
            if (fused_nodes > 0 && g_backend_type != BACKEND_TYPE_CPU)
            {
#if defined(TSG_GGML_USE_CUDA)
                // The rank's segments on its fused-op backend (it launches the owned and fused nodes and forwards the rest to
                // ggml-cuda on the same stream, which the collectives synchronize).
                if (g_backend_type == BACKEND_TYPE_CUDA && inkling_backend() != nullptr) plan.backend = inkling_backend();
                else
#endif
                {
                    const ggml_tensor* own = nullptr;
                    for (int i = 0; i < ggml_graph_n_nodes(g->graph) && own == nullptr; i++)
                        if (is_owned_node(ggml_graph_node(g->graph, i))) own = ggml_graph_node(g->graph, i);
                    set_last_error(std::string("graph builder: a ranked (tensor-parallel) graph runs TensorSharp's own nodes on ggml_cuda only, and "
                                               "this one holds '") + (own != nullptr ? own->name : "?") + "'.");
                    return 0;
                }
            }
            plan.device = g->rank;
            plan.allreduce_f32 = exact_f32 != 0;
            plan.graph = g->graph;
            plan.ar_tensor = g->tp_partials;
            plan.ar_layout = g->tp_layouts;
            // Host-expert seams beside the partials: tp_plan_segments merges their cuts into the rank's schedule.
            if (host_moe_ranks) plan.host_moe = g->host_moe;
            if (!tsg::tp_plan_segments(plan, g->tp_partials)) return 0;
            for (const Output& o : g->outputs)
                if (o.data != nullptr && !o.kept)
                    plan.extra_out.push_back({ o.tensor, o.data, static_cast<std::size_t>(o.bytes) });
            for (const Leaf& leaf : g->leaves)
                if (leaf.role == LEAF_STATE && leaf.uploaded && leaf.data != nullptr && leaf.tensor->buffer != nullptr)
                    plan.extra_out.push_back({ leaf.tensor, leaf.data, leaf.bytes });
            plan_ptrs[static_cast<std::size_t>(r)] = &plan;
        }
        // Whole-layer stages (a pipelined prompt's wavefront: one segment a graph, nothing summed between the devices): each
        // device's graph is submitted from a thread of its own. From one thread, a stage graph with more kernels than a
        // device's launch queue holds kept the host waiting in cudaLaunchKernel on that device while the next stage's device
        // had nothing yet (nsys, a 4K V4.1 prompt over four A40s: 2.75 s of 5.3 s in launches, the devices taking turns).
        // (Not across nodes: their exchanges run between segments, which whole-layer stages have none of anyway.)
        // A stage's graph with host-expert pauses (a layer split whose first layers keep their experts on the host) runs them
        // on its thread as TSGgml_GraphRun does, while the other stages' devices work on their chunks.
        bool stages = nranks > 1 && g_backend_type == BACKEND_TYPE_CUDA && cross_node == nullptr;
        for (int r = 0; r < nranks && stages; r++)
        {
            auto* g = static_cast<TsgGraph*>(handles[r]);
            stages = plans[static_cast<std::size_t>(r)].seg_end.size() == 1 && g->tp_partials.empty();
        }
        if (host_moe_graphs > 0 && !stages && !host_moe_ranks)
        {
            set_last_error("graph builder: host experts run in a ranked run of whole-layer stages, or at the same summed seams in "
                           "every tensor-parallel rank's graph.");
            return 0;
        }
        if (stages)
        {
            std::vector<std::string> errors(static_cast<std::size_t>(nranks));
            std::vector<char> done(static_cast<std::size_t>(nranks), 0);
            std::vector<std::thread> threads;
            threads.reserve(static_cast<std::size_t>(nranks));
            for (int r = 0; r < nranks; r++)
                threads.emplace_back([&, r]()
                {
                    // Nothing may leave the thread (an exception there would end the process).
                    try
                    {
                        ScopedRank scope(base + r);
                        tsg::TpRankPlan* one = plan_ptrs[static_cast<std::size_t>(r)];
                        auto* g = static_cast<TsgGraph*>(handles[r]);
                        if (g->host_moe.empty())
                        {
                            if (tsg::tp_execute_plans(&one, 1)) done[static_cast<std::size_t>(r)] = 1;
                            else errors[static_cast<std::size_t>(r)] = tsg::g_last_error;
                            return;
                        }
                        // Accelerator segments and host-expert pauses in turn, on the backend TSGgml_GraphRun picks (the
                        // fused-op backend for a graph with TensorSharp's own nodes), then the downloads tp_execute_plans makes.
                        ggml_backend_t segments_backend = graph_backend(g);
#if defined(TSG_GGML_USE_CUDA)
                        if (g->owned_nodes > 0 || g->inkling_nodes > 0)
                            if (ggml_backend_t fused = inkling_backend()) segments_backend = fused;
#endif
                        if (!tsg::host_moe_execute_segments(g->graph, g->host_moe, g->seg_end, "graph builder", segments_backend))
                        {
                            errors[static_cast<std::size_t>(r)] = tsg::g_last_error;
                            sync_backend(segments_backend);
                            return;
                        }
                        sync_backend(segments_backend);
                        sync_backend(graph_backend(g));
                        for (const auto& d : one->extra_out)
                            if (d.tensor != nullptr && d.host != nullptr && d.bytes != 0)
                                ggml_backend_tensor_get(d.tensor, d.host, 0, d.bytes);
                        done[static_cast<std::size_t>(r)] = 1;
                    }
                    catch (const std::exception& ex) { errors[static_cast<std::size_t>(r)] = ex.what(); }
                    catch (...) { errors[static_cast<std::size_t>(r)] = "an unknown exception"; }
                });
            for (std::thread& t : threads) t.join();
            for (int r = 0; r < nranks; r++)
                if (!done[static_cast<std::size_t>(r)])
                {
                    set_last_error("stage " + std::to_string(r) + ": " + errors[static_cast<std::size_t>(r)]);
                    return 0;
                }
        }
        else if (!tsg::tp_execute_plans(plan_ptrs.data(), nranks, cross_node, cross_node_user)) return 0;
        for (int r = 0; r < nranks; r++)
        {
            auto* g = static_cast<TsgGraph*>(handles[r]);
            int_outputs_to_float(g);
            if (g->greedy.empty()) continue;
            ScopedRank scope(g->rank);
            resolve_greedy_heads(g, true);
        }
        clear_last_error();
        return 1;
    }
    catch (const std::exception& ex)
    {
        set_last_error(ex.what());
        return 0;
    }
}

TSG_EXPORT int TSGgml_GraphRunRanked(void* const* handles, int nranks, const int* const* inputs,
                                     void* const* const* input_data, const std::int64_t* const* input_bytes,
                                     const int* ninputs, int exact_f32)
{
    return graph_run_ranked(handles, nranks, inputs, input_data, input_bytes, ninputs, exact_f32, nullptr, nullptr);
}

// The ranked run of one node of a multi-node tensor-parallel group (D12): this node's ranks run their plans as
// TSGgml_GraphRunRanked does, and each segment boundary's partial, once this node's ranks are summed (a gather's other
// nodes' shares zeros), goes through `cross_node` (the group's sum over the nodes, in node order) before every local
// rank takes it (tsg::tp_execute_plans). `cross_node` returns 0 to stop the run.
TSG_EXPORT int TSGgml_GraphRunRankedDistributed(void* const* handles, int nranks, const int* const* inputs,
                                                void* const* const* input_data, const std::int64_t* const* input_bytes,
                                                const int* ninputs, int exact_f32,
                                                int (*cross_node)(void* user, float* data, int count), void* cross_node_user)
{
    if (cross_node == nullptr)
    {
        set_last_error("graph builder: a distributed ranked run needs its cross-node reducer.");
        return 0;
    }
    struct Bridge { int (*fn)(void*, float*, int); void* user; };
    Bridge bridge{ cross_node, cross_node_user };
    tsg::TpDistributedAllReduce reduce = [](void* user, float* data, int count) -> bool
    {
        auto* b = static_cast<Bridge*>(user);
        return b->fn(b->user, data, count) != 0;
    };
    return graph_run_ranked(handles, nranks, inputs, input_data, input_bytes, ninputs, exact_f32, reduce, &bridge);
}

TSG_EXPORT std::int64_t TSGgml_Q6GreedyScreenBytes()
{
#if defined(TSG_GGML_USE_CUDA)
    if (g_backend_type == BACKEND_TYPE_CUDA && !tsg::multi_device_live()
        && ensure_backend() && tsg_cuda_q6_greedy_screen_supported(g_backend))
        return static_cast<std::int64_t>(tsg_cuda_q6_greedy_screen_bytes());
#endif
    return 0;
}

TSG_EXPORT int TSGgml_Q6GreedyScreenPack(const void* raw, std::int64_t raw_bytes, void* packed, std::int64_t packed_bytes)
{
#if defined(TSG_GGML_USE_CUDA)
    if (raw_bytes > 0 && packed_bytes > 0)
        return tsg_cuda_q6_greedy_screen_pack(raw, static_cast<std::size_t>(raw_bytes), packed,
            static_cast<std::size_t>(packed_bytes)) ? 1 : 0;
#else
    (void) raw; (void) raw_bytes; (void) packed; (void) packed_bytes;
#endif
    return 0;
}

// A fused region of GraphFusion `kind` over `srcs` begins: 1 or 2 when nodes of the backend's own compute it (its ops, effects
// and aliases up to the matching TSGgml_GraphFusedEnd are then numbered but not built; 2 where a caller that counts the served
// regions leaves it out, as GraphFusion.DitAttention's), 0 when its ops are built. A region nested in a served one is part of it.
TSG_EXPORT int TSGgml_GraphFusedBegin(void* handle, int kind, const int* srcs, int nsrc,
                                      const std::int64_t* ip, int nip, const float* fp, int nfp)
{
    auto* g = static_cast<TsgGraph*>(handle);
    try
    {
        if (g == nullptr || g->built) throw std::runtime_error("graph builder: no graph, or graph already built");
        if (g->serving >= 0)
        {
            g->open_regions.push_back(-1);
            return 0;
        }
        const std::size_t effects = g->effects.size();
        if (std::vector<ggml_tensor*> mixed; try_serve_delta_product(g, kind, srcs, nsrc, ip, nip, fp, nfp, mixed))
        {
            open_served(g, kind, std::move(mixed), effects);
            return 1;
        }
#if defined(TSG_GGML_USE_METAL)
        {
            std::vector<ggml_tensor*> in_graph;
            if (try_serve_gdn_step_metal(g, kind, srcs, nsrc, ip, nip, fp, nfp, in_graph)
                || try_serve_decode_attention_metal(g, kind, srcs, nsrc, fp, nfp, in_graph)
                || try_serve_sequence_rows_metal(g, kind, srcs, nsrc, ip, nip, in_graph)
                || try_serve_step_attention_metal(g, kind, srcs, nsrc, ip, nip, fp, nfp, in_graph)
                || try_serve_index_keys_metal(g, kind, srcs, nsrc, ip, nip, fp, nfp, in_graph))
            {
                open_served(g, kind, std::move(in_graph), effects);
                return 1;
            }
        }
#endif
#if defined(TSG_GGML_USE_CUDA)
        std::vector<ggml_tensor*> in_graph;
        std::string inkling_why;
        if (try_serve_inkling(g, kind, srcs, nsrc, ip, nip, fp, nfp, in_graph, inkling_why)
            || try_serve_shared_expert_gate(g, kind, srcs, nsrc, ip, nip, in_graph)
            || try_serve_inkling_stage(g, kind, srcs, nsrc, ip, nip, fp, nfp, in_graph)
            || try_serve_shared_expert_overlap(g, kind, srcs, nsrc, in_graph)
            || try_serve_hc_read(g, kind, srcs, nsrc, ip, nip, fp, nfp, in_graph)
            || try_serve_hc_thin_q6_up(g, kind, srcs, nsrc, nip, nfp, in_graph)
            || try_serve_gdn_shared_projection(g, kind, srcs, nsrc, nip, nfp, in_graph)
            || try_serve_hc_prefill_norm(g, kind, srcs, nsrc, ip, nip, fp, nfp, in_graph)
            || try_serve_hc_scatter(g, kind, srcs, nsrc, ip, nip, fp, nfp, in_graph)
            || try_serve_batched_dense_decode_attention(g, kind, srcs, nsrc, fp, nfp, in_graph)
            || try_serve_batched_qsa_keys(g, kind, srcs, nsrc, ip, nip, fp, nfp, in_graph)
            || try_serve_batched_decode_kv_stores(g, kind, srcs, nsrc, in_graph)
            || try_serve_prefill_row_join(g, kind, srcs, nsrc, nip, nfp, in_graph)
            || try_serve_gdn_output_norm(g, kind, srcs, nsrc, ip, nip, fp, nfp, in_graph)
            || try_serve_dflash_selector_top16(g, kind, srcs, nsrc, nip, nfp, in_graph)
            || try_serve_q6_screened_greedy(g, kind, srcs, nsrc, nip, nfp, in_graph)
            || try_serve_q4_expert_down(g, kind, srcs, nsrc, ip, nip, nfp, in_graph)
            || try_serve_ple_uva(g, kind, srcs, nsrc, ip, nip, in_graph)
            || try_serve_ple_conv(g, kind, srcs, nsrc, ip, nip, in_graph)
            || try_serve_prefill_causal_conv(g, kind, srcs, nsrc, nip, nfp, ip, fp, in_graph)
            || try_serve_gdn_prefill_scans(g, kind, srcs, nsrc, ip, nip, in_graph)
            || try_serve_gdn_decode(g, kind, srcs, nsrc, ip, nip, fp, nfp, in_graph))
        {
            open_served(g, kind, std::move(in_graph), effects);
            return 1;
        }
        if (kind == FUSED_INKLING_ATTENTION)
            throw std::runtime_error("graph builder: an Inkling attention region could not be served (" + inkling_why
                                     + "); its ops are a placeholder");
        if (try_serve_in_graph(g, kind, srcs, nsrc, ip, nip, fp, nfp, in_graph))
        {
            open_served(g, kind, std::move(in_graph), effects);
            g->dit_regions++;
            return 1;
        }
#endif
        if (kind == FUSED_PLE_UVA_LOOKUP)
            throw std::runtime_error("graph builder: the registered CUDA PLE lookup could not be served");
#if defined(TSG_GGML_USE_CUDA)
        if (kind == FUSED_QSA_ATTENTION) open_cuda_qsa_selection(g, srcs, nsrc, ip, nip);
#endif
        std::vector<ggml_tensor*> lowered;
        if (try_lower_dit_attention(g, kind, srcs, nsrc, fp, nfp, lowered) || try_lower_lora_linear(g, kind, srcs, nsrc, ip, nip, lowered)
            || try_lower_dit_segments(g, kind, srcs, nsrc, ip, nip, fp, nfp, lowered) || try_lower_pair_rotary(g, kind, srcs, nsrc, lowered)
            || try_lower_picks(g, kind, srcs, nsrc, ip, nip, fp, nfp, lowered)
            || try_lower_routed_experts(g, kind, srcs, nsrc, lowered) || try_lower_prompt_experts(g, kind, srcs, nsrc, lowered) || try_lower_prompt_shared_expert(g, kind, srcs, nsrc, lowered) || try_lower_step_experts(g, kind, srcs, nsrc, ip, nip, nfp, lowered)
            || try_lower_step_hc(g, kind, srcs, nsrc, ip, nip, fp, nfp, lowered) || try_lower_wide(g, kind, srcs, nsrc, ip, nip, fp, nfp, lowered) || try_lower_ngram(g, kind, srcs, nsrc, ip, nip, fp, nfp, lowered)
            || try_lower_draft(g, kind, srcs, nsrc, ip, nip, lowered) || try_lower_index_picks(g, kind, srcs, nsrc, ip, nip, lowered))
        {
            open_served(g, kind, std::move(lowered), effects);
            return 2;
        }
        if (try_serve_gdn_prompt_metal(g, kind, srcs, nsrc, ip, nip, fp, nfp, lowered))
        {
            open_served(g, kind, std::move(lowered), effects);
            return 1;
        }
        if (try_lower_hc(g, kind, srcs, nsrc, ip, nip, lowered))
        {
            open_served(g, kind, std::move(lowered), effects);
            return 2;
        }
        g->open_regions.push_back(-1);
        return 0;
    }
    catch (const std::exception& ex)
    {
        set_last_error(ex.what());
        return -1;
    }
}

// The innermost open region ends; `results` are its result nodes in the kind's order.
TSG_EXPORT int TSGgml_GraphFusedEnd(void* handle, const int* results, int nresults)
{
    auto* g = static_cast<TsgGraph*>(handle);
    try
    {
        if (g == nullptr || g->built || g->open_regions.empty()) throw std::runtime_error("graph builder: no open fused region");
        const int region = g->open_regions.back();
#if defined(TSG_GGML_USE_CUDA)
        if (g->qsa_selected.depth == static_cast<int>(g->open_regions.size())) g->qsa_selected.depth = -1;
#endif
        g->open_regions.pop_back();
        if (region >= 0 && region == g->serving)
        {
            finish_region(g, results, nresults);
            g->serving = -1;
        }
        return 1;
    }
    catch (const std::exception& ex)
    {
        set_last_error(ex.what());
        return 0;
    }
}

// Whether a leaf was bound to device memory that outlives the run (its host bytes are then
// stale after the run on a device with its own memory until synced).
TSG_EXPORT int TSGgml_GraphLeafIsResident(void* handle, int node)
{
    auto* g = static_cast<TsgGraph*>(handle);
    if (g == nullptr || !g->built) return 0;
    ggml_tensor* t = node < static_cast<int>(g->nodes.size()) && node >= 0 ? g->nodes[static_cast<std::size_t>(node)] : nullptr;
    for (const Leaf& leaf : g->leaves)
        if (leaf.tensor == t) return leaf.uploaded ? 0 : 1;
    return 0;
}

// How many greedy-head rows (OP_TOP_K ip[1] = 1) took their id from their full logits since the process started: rows
// whose candidates all tie, or that hold a NaN or an infinity (GreedyHead). For tests.
TSG_EXPORT std::int64_t TSGgml_GreedyFullRows()
{
    return g_greedy_full_rows.load(std::memory_order_relaxed);
}

// What one run of a built graph evaluates and moves, for censuses of steps (eng/lfm3/Lfm3Probe batch): out[0] its ggml
// nodes, out[1] those that run a kernel (not a no-op, view, reshape, permute or transpose, nor an empty tensor), out[2] and
// out[3] the leaves in compute memory every run uploads besides its inputs (upload_run_inputs) and their bytes, out[4] and
// out[5] the state leaves every run downloads after it and their bytes; with room for a seventh, out[6] the device bytes the
// graph keeps for its intermediates between runs (a replayable graph's own compute allocator; 0 for a one-shot graph, which
// borrows the shared one), which the decoder's graph cache bounds by; with room for an eighth, out[7] the results of its nodes
// that start off a 128-byte cache line (none on ggml_metal: new_graph_allocator). Reads the graph only. Returns the values
// written: 6 to 8, or 0 before the graph is built (on its first run).
TSG_EXPORT int TSGgml_GraphCensus(void* handle, std::int64_t* out, int n)
{
    auto* g = static_cast<TsgGraph*>(handle);
    if (g == nullptr || out == nullptr || n < 6 || !g->built || g->graph == nullptr) return 0;
    const int nodes = ggml_graph_n_nodes(g->graph);
    std::int64_t kernels = 0, off_lines = 0;
    for (int i = 0; i < nodes; i++)
    {
        const ggml_tensor* t = ggml_graph_node(g->graph, i);
        if (t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE
            || t->op == GGML_OP_TRANSPOSE || ggml_is_empty(t))
            continue;
        kernels++;
        if (t->view_src == nullptr && reinterpret_cast<std::uintptr_t>(t->data) % 128 != 0) off_lines++;
    }
    std::int64_t uploads = 0, upload_bytes = 0, downloads = 0, download_bytes = 0;
    for (const Leaf& leaf : g->leaves)
    {
        if (!leaf.uploaded || leaf.data == nullptr || leaf.tensor->buffer == nullptr) continue;
        uploads++;
        upload_bytes += static_cast<std::int64_t>(leaf.bytes);
        if (leaf.role != LEAF_STATE) continue;
        downloads++;
        download_bytes += static_cast<std::int64_t>(leaf.bytes);
    }
    out[0] = nodes + g->allocation_nodes;
    out[1] = kernels;
    out[2] = uploads;
    out[3] = upload_bytes;
    out[4] = downloads;
    out[5] = download_bytes;
    if (n < 7) return 6;
    out[6] = g->galloc != nullptr ? static_cast<std::int64_t>(ggml_gallocr_get_buffer_size(g->galloc, 0)) : 0;
    if (n < 8) return 7;
    out[7] = off_lines;
    return 8;
}

// Make `node`'s result live in `base`'s buffer at `offset` bytes (an in-place state update).
// When `base` is not resident in a persistent buffer, `fallback` (a node that copies the
// state out of `node`) runs instead.
TSG_EXPORT int TSGgml_GraphAlias(void* handle, int node, int base, std::int64_t offset, int fallback)
{
    auto* g = static_cast<TsgGraph*>(handle);
    try
    {
        if (g == nullptr || g->built) throw std::runtime_error("graph builder: no graph, or graph already built");
        if (g->serving >= 0)
        {
            g->regions[static_cast<std::size_t>(g->serving)].writes = true;
            return 1;
        }
        g->aliases.push_back({ node_at(g, node), node_at(g, base), static_cast<std::size_t>(offset), node_at(g, fallback) });
        return 1;
    }
    catch (const std::exception& ex)
    {
        set_last_error(ex.what());
        return 0;
    }
}

// Point a built graph that replays at other host memory for its states: `data` [n], each of `bytes` [n], in the order the program
// declared its STATE leaves (another request's caches of the same extents). The next runs are those of a graph built over them.
// 0, with the graph as it was, where the backend or a state refuses.
TSG_EXPORT int TSGgml_GraphRebindStates(void* handle, void* const* data, const std::int64_t* bytes, int n)
{
    auto* g = static_cast<TsgGraph*>(handle);
    try
    {
        if (g == nullptr || n < 0 || (n > 0 && (data == nullptr || bytes == nullptr))) throw std::runtime_error("graph builder: no graph or no states");
        return rebind_states(g, data, bytes, n) ? 1 : 0;
    }
    catch (const std::exception& ex)
    {
        set_last_error(ex.what());
        return 0;
    }
}
