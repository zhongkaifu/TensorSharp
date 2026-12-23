// ============================================================================
// ggml_ops_moe_pinned_window.cpp - a discrete tier's window, filled by DMA from
// pinned host copies of the experts the tier does not hold.
//
// A tier (ggml_ops_moe_hot_tier.cpp) keeps a layer's most-routed experts in
// VRAM. On unified memory it also has window slots the seams fill on demand; on
// a discrete device it had none, and every route it did not hold ran on the CPU
// (a decode step) or had its expert read from the file into staging memory and
// uploaded (a prompt span). Where the host has the memory, a load now packs the
// experts the tier does not hold into page-locked memory (MoeHostPlaces), and:
//
//   - a decode or verify step's missed experts are copied into window slots,
//     queued on the device's stream in front of the tier part, which then
//     computes every route: nothing runs on the CPU;
//   - the next seam's likely misses (its router on this layer's input, Strata's
//     read-ahead) are copied on a second stream while the device computes up to
//     it: a verify step of 3 rows misses about 2 experts a layer, 0.8 ms the
//     device otherwise waits out;
//   - a prompt span's missed experts are streamed to the device straight from
//     their places, two staging halves in turn, and their routes' sum is
//     written into the graph's own moe_out: no activation crosses the bus;
//   - an expert of the window that is routed more than one of the fixed slots
//     takes its role. No byte moves on the device: the slots exchange roles,
//     and the demoted expert is copied into the place the promoted one leaves
//     (an expert in a fixed slot has no host copy, one in the window keeps its).
//
// Where the host has no room for a place each, the places are a cache of the
// file, most-routed experts first (Basalt, jesdga95/basalt, MIT:
// docs/models/deepseek41.md "Experts in the file", src/core/expert_tier_ram.cpp):
// a step's missed expert that no place holds is read whole, around the page
// cache (ggml_ops_file_batches.cpp), into the place of the layer's expert routed
// to longest ago, and copied into its window slot from there; a prompt span
// reads its file experts into cells of page-locked
// staging, beside the groups the places hold, and leaves the places as they are.
// A span routes to most of a layer's experts, so the next span's are known well enough before its router ran: the disk reads
// the next layer's file experts, the hottest first, while the device computes up to its seam (moe_pinned_window_span_ahead).
// Before, it stood still then: a 4,096-row step of DeepSeek V4.1 Flash 1214 GSQ-RCO IQ2_XXS over two 24 GB MIG devices took
// 184 ms a layer in the span and 245 ms outside it.
// A likely miss of the next seam that only the file holds is read into a place in
// the background meanwhile (Splash, incoai/splash, Apache-2.0: ExpertStore.cpp
// planAhead), behind the reads a seam waits for.
// Unlike Basalt, whose CPU computes what it reads, the device still computes every route. Without
// this a host short of one expert's room lost the window whole: its CPU
// computed every route past the fixed slots, from the page cache or the disk.
//
// DeepSeek V4.1 Flash 1214 GSQ-RCO IQ2_XXS over two A40s (PCIe 4.0 x16, pinned
// memory at 24 GB/s; 9.1 MB an expert, 0.4 ms): a decode seam's one or two
// missed experts cost 1.1-1.4 ms on 7 host threads; a 2,013-row span spent 8.7
// of 9.7 s outside the device's graph, locking file ranges and staging experts.
//
// Every route is computed by the device's kernels, so a token's arithmetic does
// not depend on which experts the tier happens to hold.
//
// A span of experts in IQ1_M, IQ2_XXS and IQ2_XS runs on TensorSharp's own kernels (tsg_routed_ffn.h) instead of ggml's products
// of a stack, the slots' routes in front of the streamed ones; the graph then holds no tier part, and the host queues groups
// ahead of the device rather than wait for each. An 8K prompt of that model over two 24 GB MIG devices: 17.3 s -> 12.8 s.
// ============================================================================

#include "ggml_ops_internal.h"
#include "ggml_ops_precision_policy.h"
#include "ggml_ops_scaled_products.h"
#include "ggml_ops_file_batches.h"
#include "dsv41_engram_io.h"
#include "tsg_routed_ffn.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace tsg
{
    MoeHostPlaces::~MoeHostPlaces()
    {
        for (const std::shared_ptr<FileBatch>& batch : reading)
            if (batch != nullptr) (void)file_batch_wait(*batch);
        if (traded != nullptr) ggml_backend_event_free(traded);
        if (buffer != nullptr) ggml_backend_buffer_free(buffer);
    }

    namespace
    {
        // Places packed for a layer whose tier is not registered yet, by the layer's gate stack.
        std::mutex g_places_mutex;
        std::unordered_map<const void*, std::shared_ptr<MoeHostPlaces>> g_places;

        // Process totals (TSGgml_MoePinnedWindowCounters): experts copied into window slots, role exchanges, prompt spans
        // streamed from places, the experts they streamed, their bytes; the experts read from the file for steps, for spans,
        // ahead of steps, and those of the last that the step routed to; read ahead of spans, and those the span routed to; spans
        // whose every route, the slots' too, the routed-expert kernels computed.
        std::atomic<long long> g_window_counters[12];

        bool window_timing()
        {
            static const bool s_on = [] { const char* e = std::getenv("TS_HOST_MOE_TIMING"); return e != nullptr && e[0] != '0'; }();
            return s_on;
        }

        // TS_HOST_MOE_TIMING=2: a prompt span's time by part. It waits for the device after each, so copies and products that
        // run beside each other otherwise no longer do.
        bool span_parts_timing()
        {
            static const bool s_on = [] { const char* e = std::getenv("TS_HOST_MOE_TIMING"); return e != nullptr && e[0] == '2'; }();
            return s_on;
        }

        std::size_t align_up(std::size_t n, std::size_t a) { return (n + a - 1) / a * a; }

        // Slot `slot`'s bytes of one part of the tier, as a tensor the async copies take.
        ggml_tensor slot_view(const MoeHotTier& tier, int part, int slot)
        {
            ggml_tensor view{};
            view.type = GGML_TYPE_I8;
            view.ne[0] = static_cast<std::int64_t>(tier.stride[part]);
            view.ne[1] = view.ne[2] = view.ne[3] = 1;
            view.nb[0] = 1;
            view.nb[1] = view.nb[2] = view.nb[3] = tier.stride[part];
            view.buffer = tier.buffer;
            view.data = static_cast<std::uint8_t*>(ggml_backend_buffer_get_base(tier.buffer)) + tier.offset[part]
                + static_cast<std::size_t>(slot) * tier.stride[part];
            return view;
        }

        // Queues expert `expert`'s copy into slot `slot` on `stream` (the seam's backend, or the second stream).
        void queue_fill(ggml_backend_t stream, const MoeHotTier& tier, int expert, int slot)
        {
            const MoeHostPlaces& places = *tier.places;
            for (int part = 0; part < 3; ++part)
            {
                ggml_tensor view = slot_view(tier, part, slot);
                ggml_backend_tensor_set_async(stream, &view, places.at(part, expert), 0, tier.stride[part]);
            }
        }

        // Expert `expert`'s three parts, read from the file to `to`.
        void add_file_reads(std::vector<FileRead>& reads, const MoeHostPlaces& places, int expert, std::uint8_t* const to[3])
        {
            for (int part = 0; part < 3; ++part)
                reads.push_back({ places.file[part], places.file_at[part] + static_cast<std::uint64_t>(expert) * places.stride[part],
                    places.stride[part], to[part] });
        }

        // Place `p` holds no expert.
        void place_clear(MoeHostPlaces& places, std::size_t p)
        {
            if (places.owner_of[p] >= 0) places.place_of[static_cast<std::size_t>(places.owner_of[p])] = -1;
            places.owner_of[p] = -1;
            places.used[p] = 0;
        }

        // Returns once nothing is being read into place `p`; a read that failed leaves it empty.
        void place_settle(MoeHostPlaces& places, std::size_t p)
        {
            std::shared_ptr<FileBatch>& batch = places.reading[p];
            if (batch == nullptr) return;
            if (!file_batch_wait(*batch)) place_clear(places, p);
            batch.reset();
        }

        // Returns once no exchanged expert is still being copied into a place (moe_pinned_window_trade).
        void places_trade_settle(MoeHostPlaces& places)
        {
            if (!places.trading) return;
            ggml_backend_event_synchronize(places.traded);
            places.trading = false;
        }

        // The place to read an expert into: the one routed to longest ago, of those neither this step (used past `floor`)
        // nor a queued read-ahead reads. -1: none. (A wrong guess may still be on its way there, from many steps ago: waited
        // for, not passed over, so that what the places hold never depends on how fast the disk was.)
        int place_to_reuse(MoeHostPlaces& places, std::uint64_t floor)
        {
            int at = -1;
            for (std::size_t p = 0; p < places.used.size(); ++p)
                if (places.used[p] <= floor && (at < 0 || places.used[p] < places.used[static_cast<std::size_t>(at)])) at = static_cast<int>(p);
            if (at >= 0) place_settle(places, static_cast<std::size_t>(at));
            return at;
        }

        // Gives place `place` to expert `e`; the caller reads the expert into it.
        void place_give(MoeHostPlaces& places, int place, int e)
        {
            const auto p = static_cast<std::size_t>(place);
            place_clear(places, p);
            places.owner_of[p] = e;
            places.place_of[static_cast<std::size_t>(e)] = place;
            places.used[p] = places.clock;
        }

        void add_place_reads(std::vector<FileRead>& reads, const MoeHostPlaces& places, int expert, int place)
        {
            std::uint8_t* to[3];
            for (int part = 0; part < 3; ++part) to[part] = places.base[part] + static_cast<std::size_t>(place) * places.stride[part];
            add_file_reads(reads, places, expert, to);
        }

        // ---- Streaming a span's experts: a second stream's copies, and their staging ----------------------------------------
        // One staging half's bytes (TSGgml_MoePinnedWindowSetStaging: tests).
        std::atomic<std::size_t> g_stream_half{ std::size_t(256) << 20 };
        constexpr int kStreamMinRoutes = 32;   // ggml-cuda takes its vector kernels for a batch of up to 8 (kGroupedMinRoutes)

        struct WindowStream
        {
            std::mutex mutex;
            ggml_backend_t backend = nullptr;      // the seam's backend this state belongs to
            ggml_backend_t uploader = nullptr;     // a second ggml-cuda stream of the same device: a group's copy beside the compute
            ggml_backend_event_t uploaded[2] = {};
            ggml_backend_event_t ahead_ready = nullptr;   // behind the last copy moe_pinned_window_prefetch queued
            ggml_backend_event_t computed[2] = {};   // behind the kernels that last read a staging half (stream_span)
            bool computing[2] = {};
            ggml_backend_event_t seam = nullptr;   // the seams' own stream, as a seam's exchanges found it (moe_pinned_window_trade)
            ggml_backend_buffer_t staging = nullptr;
            std::size_t staging_size = 0;
            std::size_t half_limit = 0;            // one staging half's bytes at most on a device that ran out of memory for a span; 0: none did
            ggml_backend_buffer_t rows = nullptr;  // each route's weighted output, a zero row, the padding's rows
            std::size_t rows_size = 0;
            ggml_backend_buffer_t work = nullptr;  // what the routed-expert kernels work in (tsg_routed_ffn.h)
            std::size_t work_size = 0;
            // Page-locked cells of one expert each, which the file's experts are read into on their way to a span (places that
            // spill): this span's, and the next one's read ahead.
            struct Cell { std::uint64_t places = 0; int expert = -1; std::shared_ptr<FileBatch> batch; };
            ggml_backend_buffer_t host = nullptr;
            std::size_t host_size = 0, cell_bytes = 0;
            std::vector<Cell> cells;
            // The experts to read ahead of the next span, likeliest first, for the layer whose places have this id.
            struct { std::uint64_t places = 0; std::vector<int> experts; std::size_t next = 0; } ahead;
            int last_rows = 0, last_reads = 0;   // the last span's, and the experts it took from the file
            void release_cell(Cell& cell)
            {
                if (cell.batch != nullptr) file_batch_cancel(*cell.batch);
                cell = {};
            }
            void release_host()
            {
                for (Cell& cell : cells) release_cell(cell);
                cells.clear();
                ahead.places = 0;
                cell_bytes = 0;
                if (host == nullptr) return;
                if (uploader != nullptr) sync_backend(uploader);
                ggml_backend_buffer_free(host);
                host = nullptr;
                host_size = 0;
            }
            void release_device()
            {
                if (staging == nullptr && rows == nullptr && work == nullptr) return;
                if (uploader != nullptr) sync_backend(uploader);
                for (ggml_backend_buffer_t* b : { &staging, &rows, &work })
                {
                    if (*b != nullptr) ggml_backend_buffer_free(*b);
                    *b = nullptr;
                }
                staging_size = rows_size = work_size = 0;
            }
            bool open(ggml_backend_t b)
            {
                if (backend == b && uploader != nullptr) return true;
                // Another backend: the last one, and everything allocated on it, is gone with its device context.
                backend = b;
                staging = rows = work = nullptr;
                staging_size = rows_size = work_size = half_limit = 0;
                ggml_backend_dev_t dev = ggml_backend_get_device(b);
                uploader = dev != nullptr ? ggml_backend_dev_init(dev, nullptr) : nullptr;
                for (ggml_backend_event_t* pair : { uploaded, computed })
                    for (int h = 0; h < 2; ++h) pair[h] = uploader != nullptr ? ggml_backend_event_new(dev) : nullptr;
                ahead_ready = uploader != nullptr ? ggml_backend_event_new(dev) : nullptr;
                seam = uploader != nullptr ? ggml_backend_event_new(dev) : nullptr;
                return uploader != nullptr && uploaded[0] != nullptr && uploaded[1] != nullptr && computed[0] != nullptr
                    && computed[1] != nullptr && ahead_ready != nullptr && seam != nullptr;
            }
        };
        WindowStream g_stream[TSG_MAX_DEVICES];

        // ---- A span's file experts: cells of page-locked memory ------------------------------------------------------------
        // All the cells' bytes at most (a load leaves them beside the places: ModelBase.PinnedSpanCells).
        constexpr std::size_t kSpanCellBytes = std::size_t(1) << 30;
        constexpr std::size_t kReadPage = 4096;

        // Where part `part` of expert `expert` lies in its cell: at its own offset inside a page of the file, so that all but the
        // ends of an unbuffered read land in place.
        std::size_t cell_part(const MoeHostPlaces& places, int part, int expert)
        {
            std::size_t at = 0;
            for (int p = 0; p < part; ++p) at += align_up(places.stride[p], kReadPage) + kReadPage;
            return at + static_cast<std::size_t>((places.file_at[part] + static_cast<std::uint64_t>(expert) * places.stride[part]) % kReadPage);
        }

        // Cells that take this layer's experts, `least` of them at least. (Layers of a mixed quantization differ in size: the
        // cells keep the largest seen.) False: too small ones are in use (`idle`: they may be given up), or no memory.
        bool open_cells(WindowStream& stream, const MoeHostPlaces& places, int least, bool idle)
        {
            const std::size_t need = std::max(cell_part(places, 2, 0) + align_up(places.stride[2], kReadPage) + kReadPage, stream.cell_bytes);
            if (stream.cell_bytes == need && static_cast<int>(stream.cells.size()) >= least) return true;
            if (!idle && std::any_of(stream.cells.begin(), stream.cells.end(), [](const auto& cell) { return cell.expert >= 0; })) return false;
            for (WindowStream::Cell& cell : stream.cells) stream.release_cell(cell);
            const std::size_t want = std::max(static_cast<std::size_t>(least) * need,
                std::min(kSpanCellBytes, 2 * static_cast<std::size_t>(places.num_experts) * need));
            if (stream.host_size < want)
            {
                stream.release_host();
                ggml_backend_buffer_type_t locked = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(stream.backend));
                for (std::size_t bytes = want; stream.host == nullptr && locked != nullptr && bytes >= static_cast<std::size_t>(least) * need;
                     bytes = bytes > static_cast<std::size_t>(least) * need ? std::max(bytes / 2, static_cast<std::size_t>(least) * need) : 0)
                    if ((stream.host = ggml_backend_buft_alloc_buffer(locked, bytes)) != nullptr) stream.host_size = bytes;
                if (stream.host == nullptr) return false;
            }
            stream.cell_bytes = need;
            stream.cells.assign(stream.host_size / need, {});
            return true;
        }

        std::uint8_t* cell_at(const WindowStream& stream, std::size_t cell)
        {
            // (The buffer's base is page-aligned already where the driver locked whole pages.)
            return static_cast<std::uint8_t*>(ggml_backend_buffer_get_base(stream.host)) + cell * stream.cell_bytes;
        }

        // Starts reading expert `expert` into a free cell; its index, or -1 where none is free.
        int read_to_cell(WindowStream& stream, const MoeHostPlaces& places, int expert, bool background)
        {
            const auto free = std::find_if(stream.cells.begin(), stream.cells.end(), [](const auto& cell) { return cell.expert < 0; });
            if (free == stream.cells.end()) return -1;
            const auto at = static_cast<std::size_t>(free - stream.cells.begin());
            std::uint8_t* to[3];
            for (int part = 0; part < 3; ++part) to[part] = cell_at(stream, at) + cell_part(places, part, expert);
            std::vector<FileRead> reads;
            add_file_reads(reads, places, expert, to);
            *free = { places.id, expert, file_batch_start(std::move(reads), background) };
            return static_cast<int>(at);
        }

        // Reads what the next span over `tier` will likely take from the file into the free cells: the experts that neither the
        // device nor a place holds, the hottest first (before any route of this load, the profile's order).
        void span_ahead(WindowStream& stream, const MoeHotTier& tier, int rows, int used)
        {
            const MoeHostPlaces& places = *tier.places;
            if (!places.spills || moe_tier_prefetch_k() <= 0 || stream.backend != tier.backend) return;
            auto& ahead = stream.ahead;
            if (ahead.places != places.id)
            {
                if (!open_cells(stream, places, 1, /*idle=*/false)) return;
                ahead.places = places.id;
                ahead.next = 0;
                ahead.experts.clear();
                for (int e : places.ranking)
                    if (tier.slot_of[static_cast<std::size_t>(e)] < 0 && places.place_of[static_cast<std::size_t>(e)] < 0) ahead.experts.push_back(e);
                if (!tier.heat.empty())
                    std::stable_sort(ahead.experts.begin(), ahead.experts.end(),
                        [&](int a, int b) { return tier.heat[static_cast<std::size_t>(a)] > tier.heat[static_cast<std::size_t>(b)]; });
                // About as many as the last span of as many rows took; a narrow one routes to few of them.
                std::size_t want = static_cast<std::size_t>(rows) * static_cast<std::size_t>(used) / 16;
                if (stream.last_rows == rows) want = std::min(want, static_cast<std::size_t>(stream.last_reads) * 5 / 4 + 4);
                if (ahead.experts.size() > want) ahead.experts.resize(want);
            }
            for (; ahead.next < ahead.experts.size(); ++ahead.next)
            {
                if (read_to_cell(stream, places, ahead.experts[ahead.next], /*background=*/true) < 0) return;
                g_window_counters[9].fetch_add(1, std::memory_order_relaxed);
            }
        }

        // ---- The routed experts' heat -------------------------------------------------------------------------------
        // A route adds `heat_unit` to its expert, and the unit grows by a half-life of kHeatHalfLife decode steps: counts
        // decay without touching every expert each step. A prompt span counts as at most kHeatPromptRows steps, its routes
        // scaled to that, so that one long prompt does not outweigh everything a conversation decodes.
        constexpr float kHeatHalfLife = 128.0f;
        constexpr int kHeatPromptRows = 64;
        constexpr float kHeatPrior = 4.0f;    // a profile-chosen slot's starting heat
        constexpr float kHeatFloor = 2.0f;    // a promotion's evidence, in routes of now
        constexpr float kHeatMargin = 1.5f;   // promoted: heat > margin x the demoted one's + one route
        constexpr int kPromotionsDecode = 1, kPromotionsPrompt = 16;

        void heat_open(MoeHotTier& tier)
        {
            if (tier.heat.empty())
            {
                tier.heat_unit = 1.0f;
                tier.heat.assign(static_cast<std::size_t>(tier.num_experts), 0.0f);
                for (int s : tier.fixed_slots) tier.heat[static_cast<std::size_t>(tier.expert_of[s])] = tier.places->profiled ? kHeatPrior : 0.0f;
            }
        }

        void heat_add(MoeHotTier& tier, const std::int32_t* ids, int rows, int used)
        {
            heat_open(tier);
            const int steps = std::min(rows, kHeatPromptRows);
            const float each = tier.heat_unit * static_cast<float>(steps) / static_cast<float>(rows);
            for (std::size_t i = 0, n = static_cast<std::size_t>(rows) * used; i < n; ++i)
                tier.heat[static_cast<std::size_t>(ids[i])] += each;
            tier.heat_unit *= std::exp2(static_cast<float>(steps) / kHeatHalfLife);
            if (tier.heat_unit > 1e18f)
            {
                for (float& h : tier.heat) h /= tier.heat_unit;
                tier.heat_unit = 1.0f;
            }
        }
    }

    bool moe_pinned_window_enabled()
    {
        // ggml_cuda only: the ggml_vulkan seams queue their transfers on their own arena (HostMoeSeamIo).
        return g_backend_type == BACKEND_TYPE_CUDA;
    }

    std::shared_ptr<MoeHostPlaces> moe_host_places_take(const void* gate)
    {
        std::lock_guard<std::mutex> lock(g_places_mutex);
        auto it = g_places.find(gate);
        if (it == g_places.end()) return nullptr;
        std::shared_ptr<MoeHostPlaces> places = std::move(it->second);
        g_places.erase(it);
        return places;
    }

    void moe_host_places_drop(const void* gate)
    {
        std::lock_guard<std::mutex> lock(g_places_mutex);
        if (gate == nullptr) g_places.clear();
        else g_places.erase(gate);
    }

    // The tier's roles and first window contents: slots [0, fixed) hold the profile's experts, the rest the window, filled with
    // the first experts of the places (the load packs them most-routed first), so that every slot holds a whole expert from the
    // start (a route without a slot still names one, at weight 0: 0 x an undefined NaN is NaN).
    void moe_pinned_window_open(MoeHotTier& tier)
    {
        {
            // (A load's spans start with whole groups again: an earlier model's shortage is not this one's.)
            WindowStream& stream = g_stream[g_active_rank];
            std::lock_guard<std::mutex> lock(stream.mutex);
            stream.half_limit = 0;
        }
        const MoeHostPlaces& places = *tier.places;
        tier.fixed_slots.clear();
        tier.window_slots.clear();
        for (int s = 0; s < tier.fixed; ++s) tier.fixed_slots.push_back(s);
        for (int s = tier.fixed; s < tier.count; ++s) tier.window_slots.push_back(s);
        for (std::size_t w = 0; w < tier.window_slots.size() && w < places.order.size(); ++w)
        {
            const int slot = tier.window_slots[w], e = places.order[w];
            tier.expert_of[slot] = e;
            tier.slot_of[e] = slot;
            queue_fill(tier.backend, tier, e, slot);
        }
        sync_backend(tier.backend);
    }

    // Gives this step's missed experts window slots: the least recently used ones the step does not route itself. A prompt
    // span's go in by their routes (each then costs the span no staging), a step's in route order. The copies are queued by
    // moe_pinned_window_fill once the seam has written the plan.
    void moe_pinned_window_claim(MoeHotTier& tier, const std::int32_t* ids, std::size_t routes, bool prompt,
        const std::vector<std::int32_t>& skipped, std::uint64_t step)
    {
        if (!tier.places->trades.empty()) moe_pinned_window_trade(tier);   // (a step that failed behind its exchange)
        static thread_local std::vector<std::pair<int, int>> s_missed;   // (routes, expert), in route order
        static thread_local std::vector<int> s_at;
        s_missed.clear();
        s_at.assign(static_cast<std::size_t>(tier.num_experts), -1);
        for (std::size_t i = 0; i < routes; ++i)
        {
            const int e = ids[i];
            if (tier.slot_of[e] >= 0) continue;
            int& at = s_at[static_cast<std::size_t>(e)];
            if (at < 0)
            {
                if (std::find(skipped.begin(), skipped.end(), e) != skipped.end()) continue;
                at = static_cast<int>(s_missed.size());
                s_missed.emplace_back(0, e);
            }
            ++s_missed[static_cast<std::size_t>(at)].first;
        }
        if (prompt)
            std::stable_sort(s_missed.begin(), s_missed.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        MoeHostPlaces& places = *tier.places;
        // Places that spill: this step's experts keep theirs, and a step's missed experts that have none are read into the
        // places used longest ago (a prompt span streams those from the file instead: moe_pinned_window_stream).
        struct Read { int expert, place, slot, before; std::uint64_t slot_use; bool ahead; };
        static thread_local std::vector<Read> s_reads;
        s_reads.clear();
        const std::uint64_t floor = tier.ahead_pending ? std::min(places.ahead_from, places.clock) : places.clock;
        if (places.spills)
        {
            ++places.clock;
            // (A span streams from the places on another stream: whatever is being read into one lands first.)
            for (std::size_t p = 0; prompt && p < places.reading.size(); ++p) place_settle(places, p);
            for (std::size_t i = 0; i < routes; ++i)
                if (const int place = places.place_of[static_cast<std::size_t>(ids[i])]; place >= 0)
                    places.used[static_cast<std::size_t>(place)] = places.clock;
        }
        for (const auto& [count, e] : s_missed)
        {
            int place = places.place_of[static_cast<std::size_t>(e)];
            // Read ahead already (or still being): what is left of it goes first, and the slot's copy waits for it below.
            const bool ahead = place >= 0 && places.spills && places.reading[static_cast<std::size_t>(place)] != nullptr;
            const bool read = place < 0;
            if (read && (prompt || !places.spills || (place = place_to_reuse(places, floor)) < 0)) continue;
            int victim = -1;
            for (int s : tier.window_slots)
                if (tier.step_used[s] != step && (victim < 0 || tier.last_use[s] < tier.last_use[victim])) victim = s;
            if (victim < 0) { if (!prompt) ++tier.overflow; break; }
            if (read) place_give(places, place, e);
            if (read || ahead) s_reads.push_back({ e, place, victim, tier.expert_of[victim], tier.last_use[victim], ahead });
            if (tier.expert_of[victim] >= 0) tier.slot_of[tier.expert_of[victim]] = -1;
            tier.expert_of[victim] = e;
            tier.slot_of[e] = victim;
            tier.step_used[victim] = step;
            tier.last_use[victim] = ++tier.clock;
            ++tier.misses;
            tier.fills.emplace_back(e, victim);
        }
        if (s_reads.empty()) return;
        // Nothing on the device still reads these places: every copy queued from one before this step's seam was followed by
        // a seam that waited for the device, and a read-ahead's are not reused while it is pending. (An exchange's copies are
        // waited for here: with few places one may be reused at once.)
        places_trade_settle(places);
        std::vector<FileRead> batch;
        batch.reserve(3 * s_reads.size());
        long long now = 0;
        for (const Read& r : s_reads)
            if (!r.ahead) { add_place_reads(batch, places, r.expert, r.place); ++now; }
        bool landed = !host_moe_seam_fault(kSeamFaultFileRead);
        const std::shared_ptr<FileBatch> missed = file_batch_start(std::move(batch));
        for (const Read& r : s_reads)
        {
            if (!r.ahead) continue;
            std::shared_ptr<FileBatch>& reading = places.reading[static_cast<std::size_t>(r.place)];
            landed &= file_batch_wait(*reading);
            reading.reset();
        }
        landed &= file_batch_wait(*missed);
        if (landed)
        {
            g_window_counters[5].fetch_add(now, std::memory_order_relaxed);
            g_window_counters[8].fetch_add(static_cast<long long>(s_reads.size()) - now, std::memory_order_relaxed);
            return;
        }
        // A failed read: its slots keep the experts they hold, its places hold none, and the host computes the routes.
        for (auto r = s_reads.rbegin(); r != s_reads.rend(); ++r)
        {
            place_clear(places, static_cast<std::size_t>(r->place));
            tier.slot_of[r->expert] = -1;
            tier.expert_of[r->slot] = r->before;
            if (r->before >= 0) tier.slot_of[r->before] = r->slot;
            tier.last_use[r->slot] = r->slot_use;
            tier.fills.erase(std::remove(tier.fills.begin(), tier.fills.end(), std::make_pair(r->expert, r->slot)), tier.fills.end());
        }
    }

    void moe_pinned_window_fill(MoeHotTier& tier)
    {
        if (tier.ahead_pending)
        {
            // Behind the predicted experts' copies: this step's tier part reads their slots, and what this seam queues next may
            // write over a place they were read from (moe_pinned_window_adapt).
            WindowStream& stream = g_stream[g_active_rank];
            std::lock_guard<std::mutex> lock(stream.mutex);
            if (stream.backend == tier.backend && stream.ahead_ready != nullptr) ggml_backend_event_wait(tier.backend, stream.ahead_ready);
            tier.ahead_pending = false;
        }
        if (tier.fills.empty()) return;
        // (A slot an exchange demoted is still being copied out, a place it wrote may be what a fill reads.)
        if (tier.places->trading)
        {
            ggml_backend_event_wait(tier.backend, tier.places->traded);
            tier.places->trading = false;
        }
        for (const auto& [e, slot] : tier.fills) queue_fill(tier.backend, tier, e, slot);
        g_window_counters[0].fetch_add(static_cast<long long>(tier.fills.size()), std::memory_order_relaxed);
        tier.fills.clear();
    }

    void moe_pinned_window_prefetch(MoeHotTier& tier, const float* logits, int T)
    {
        // The tier's slots are idle: its last step's part ran before the seam this is called from read its own routes.
        if (tier.places == nullptr || logits == nullptr || T <= 0 || tier.ahead_pending || tier.window_slots.empty()) return;
        static thread_local std::vector<std::pair<float, int>> guesses;
        moe_tier_guesses(tier, logits, T, guesses);
        if (guesses.empty()) return;
        MoeHostPlaces& places = *tier.places;
        WindowStream& stream = g_stream[g_active_rank];
        std::lock_guard<std::mutex> lock(stream.mutex);
        if (g_backend != tier.backend || !stream.open(g_backend)) return;
        // At most half the window, so a wrong guess never empties it.
        const std::size_t limit = std::min(guesses.size(), std::max<std::size_t>(1, tier.window_slots.size() / 2));
        const std::uint64_t before = tier.clock;
        places.ahead_from = places.clock++;
        tier.prefetched.clear();
        static thread_local std::vector<int> from_file;
        from_file.clear();
        for (std::size_t i = 0; i < limit; ++i)
        {
            const int e = guesses[i].second;
            // (An earlier step's guess the step did not route to has had that long to land.)
            if (const int place = places.place_of[static_cast<std::size_t>(e)]; place >= 0 && places.spills)
                place_settle(places, static_cast<std::size_t>(place));
            if (places.place_of[static_cast<std::size_t>(e)] < 0)
            {
                if (places.spills) from_file.push_back(e);
                continue;
            }
            int victim = -1;   // the least recently used window slot this batch has not taken
            for (int s : tier.window_slots)
                if (tier.last_use[s] <= before && (victim < 0 || tier.last_use[s] < tier.last_use[victim])) victim = s;
            if (victim < 0) break;
            if (tier.expert_of[victim] >= 0) tier.slot_of[tier.expert_of[victim]] = -1;
            tier.expert_of[victim] = e;
            tier.slot_of[e] = victim;
            tier.last_use[victim] = ++tier.clock;
            queue_fill(stream.uploader, tier, e, victim);
            if (places.spills) places.used[static_cast<std::size_t>(places.place_of[static_cast<std::size_t>(e)])] = places.clock;
            tier.prefetched.push_back(victim);
        }
        // Those only the file holds go to places, a batch each, so that the seam waits for no more than the ones it routes to.
        if (!from_file.empty()) places_trade_settle(places);
        for (int e : from_file)
        {
            const int place = place_to_reuse(places, places.ahead_from);
            if (place < 0) break;
            place_give(places, place, e);
            std::vector<FileRead> batch;
            add_place_reads(batch, places, e, place);
            places.reading[static_cast<std::size_t>(place)] = file_batch_start(std::move(batch), /*background=*/true);
            g_window_counters[7].fetch_add(1, std::memory_order_relaxed);
        }
        if (tier.prefetched.empty()) return;
        ggml_backend_event_record(stream.ahead_ready, stream.uploader);
        tier.ahead_pending = true;
        moe_tier_prefetch_count(static_cast<int>(tier.prefetched.size()));
    }

    int moe_pinned_window_adapt(MoeHotTier& tier, const std::int32_t* ids, int rows, int used)
    {
        heat_add(tier, ids, rows, used);
        if (!moe_tier_adapt_enabled()) return 0;
        MoeHostPlaces& places = *tier.places;
        const int most = rows >= kHeatPromptRows ? kPromotionsPrompt : kPromotionsDecode;
        int exchanged = 0;
        for (; exchanged < most; ++exchanged)
        {
            auto hotter = [&](int a, int b) { return tier.heat[tier.expert_of[a]] < tier.heat[tier.expert_of[b]]; };
            auto in = std::max_element(tier.window_slots.begin(), tier.window_slots.end(), hotter);
            auto out = std::min_element(tier.fixed_slots.begin(), tier.fixed_slots.end(), hotter);
            if (in == tier.window_slots.end() || out == tier.fixed_slots.end()) break;
            const int promoted = tier.expert_of[*in], demoted = tier.expert_of[*out];
            if (tier.heat[promoted] < kHeatFloor * tier.heat_unit
                || tier.heat[promoted] <= kHeatMargin * tier.heat[demoted] + tier.heat_unit)
                break;
            // The demoted expert's bytes go into the promoted one's place (moe_pinned_window_trade). (Places that spill: the
            // promoted one's may have gone to another expert; the demoted one is then in the file only.)
            const int place = places.place_of[static_cast<std::size_t>(promoted)];
            if (place >= 0) places.trades.emplace_back(*out, place);
            places.place_of[static_cast<std::size_t>(demoted)] = place;
            places.place_of[static_cast<std::size_t>(promoted)] = -1;
            if (place >= 0) places.owner_of[static_cast<std::size_t>(place)] = demoted;
            std::swap(*in, *out);
        }
        if (exchanged > 0) g_window_counters[1].fetch_add(exchanged, std::memory_order_relaxed);
        return exchanged;
    }

    void moe_pinned_window_trade(MoeHotTier& tier)
    {
        MoeHostPlaces& places = *tier.places;
        if (places.trades.empty()) return;
        // On the second stream: the device computes on while the demoted experts leave (as many a decode step as a sixth of its
        // fills). Behind what the seams' stream holds now, the fill that read a promoted expert's place among it.
        WindowStream& stream = g_stream[g_active_rank];
        std::lock_guard<std::mutex> lock(stream.mutex);
        if (places.traded == nullptr) places.traded = ggml_backend_event_new(ggml_backend_get_device(tier.backend));
        const bool beside = places.traded != nullptr && g_backend == tier.backend && stream.open(tier.backend);
        ggml_backend_t on = beside ? stream.uploader : tier.backend;
        if (beside)
        {
            ggml_backend_event_record(stream.seam, tier.backend);
            ggml_backend_event_wait(on, stream.seam);
        }
        for (const auto& [slot, place] : places.trades)
            for (int part = 0; part < 3; ++part)
            {
                ggml_tensor view = slot_view(tier, part, slot);
                ggml_backend_tensor_get_async(on, &view,
                    places.base[part] + static_cast<std::size_t>(place) * places.stride[part], 0, tier.stride[part]);
            }
        places.trades.clear();
        if (beside)
        {
            ggml_backend_event_record(places.traded, on);
            places.trading = true;
        }
        else sync_backend(tier.backend);
    }

    namespace
    {
        bool device_buffer(ggml_backend_t backend, ggml_backend_buffer_t& buf, std::size_t& size, std::size_t want)
        {
            if (buf != nullptr && size >= want) return true;
            if (buf != nullptr) ggml_backend_buffer_free(buf);
            buf = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), want);
            size = buf != nullptr ? want : 0;
            return buf != nullptr;
        }

        // A leaf of `ctx` over a placed F32 [hidden, rows] tensor of the step's graph.
        ggml_tensor* alias_rows(ggml_context* ctx, const ggml_tensor* t, int hidden, int rows)
        {
            const ggml_tensor* base = t->view_src != nullptr ? t->view_src : t;
            ggml_tensor* a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, rows);
            return a != nullptr && ggml_backend_tensor_alloc(base->buffer, a, t->data) == GGML_STATUS_SUCCESS ? a : nullptr;
        }
    }

#if !defined(TSG_GGML_USE_CUDA)
    // (No pinned window opens on another backend, so nothing past the first is called.)
    bool cuda_routed_ffn_takes(ggml_backend*, const int*, int, int) { return false; }
    std::size_t cuda_routed_ffn_work_bytes(int, int, bool) { return 0; }
    std::size_t cuda_routed_ffn_fold_bytes(int, int) { return 0; }
    void cuda_routed_ffn_rows(ggml_backend*, const RoutedFfnStacks&, const float*, const std::vector<RoutedFfnRoute>&, float*, void*) {}
    void cuda_routed_ffn_sums(ggml_backend*, const RoutedFfnStacks&, const float*, const std::vector<RoutedFfnRoute>&, float*, int, void*) {}
    void cuda_routed_ffn_fold(ggml_backend*, const float*, int, const std::int32_t*, int, int, float*, bool, void*) {}
#endif

    bool moe_pinned_window_streams(const MoeHotTier& tier, const HostMoeSegment& hm)
    {
        return tier.places != nullptr && hm.up_data != nullptr && hm.gate_bias == nullptr && hm.up_bias == nullptr
            && hm.down_bias == nullptr && !hm.has_expert_scales() && hm.up_scales == nullptr && hm.q8_fp4_activations == 0
            && hm.tp_reduced == 0 && hm.activation == 0;
    }

    void moe_pinned_window_release_staging()
    {
        WindowStream& stream = g_stream[g_active_rank];
        std::lock_guard<std::mutex> lock(stream.mutex);
        if (stream.backend == g_backend) stream.release_device();
    }

    void moe_pinned_window_quiesce(ggml_backend_t backend)
    {
        for (WindowStream& stream : g_stream)
        {
            std::lock_guard<std::mutex> lock(stream.mutex);
            if (stream.backend == backend && stream.uploader != nullptr)
            {
                sync_backend(stream.uploader);
                stream.release_host();
            }
        }
    }

    void moe_pinned_window_span_ahead(const MoeHotTier& tier, int rows, int used)
    {
        if (tier.places == nullptr || !tier.places->spills || rows <= TSG_PRECISION_DECODE_COLUMNS) return;
        WindowStream& stream = g_stream[g_active_rank];
        std::lock_guard<std::mutex> lock(stream.mutex);
        if (g_backend == tier.backend && stream.open(g_backend)) span_ahead(stream, tier, rows, used);
    }

    // Whether the routed-expert kernels (tsg_routed_ffn.h) compute a span of this tier's experts, rather than ggml's products of a
    // stack: IQ1_M (which ggml-cuda dequantizes, an expert at a time) and the IQ2 types. TS_GGML_CUDA_ROUTED_FFN=0: never.
    static bool routed_kernels(const MoeHotTier& tier, const HostMoeSegment& hm)
    {
        const char* off = std::getenv("TS_GGML_CUDA_ROUTED_FFN");
        return !(off != nullptr && std::strcmp(off, "0") == 0) && g_backend_type == BACKEND_TYPE_CUDA
            && hm.moe_in->type == GGML_TYPE_F32 && ggml_is_contiguous(hm.moe_in) && ggml_is_contiguous(hm.moe_out)
            && cuda_routed_ffn_takes(g_backend, tier.type, hm.hidden, hm.n_ff);
    }

    // The kernels' memory for a span of up to `depth` streamed routes a row; `sums`: and the held routes' sums.
    static bool routed_work(WindowStream& stream, const HostMoeSegment& hm, int depth, bool sums)
    {
        const std::size_t bytes = std::max(cuda_routed_ffn_work_bytes(hm.hidden, hm.n_ff, sums), cuda_routed_ffn_fold_bytes(depth, hm.seq_len));
        return !host_moe_seam_fault(kSeamFaultStreamAlloc) && device_buffer(g_backend, stream.work, stream.work_size, bytes);
    }

    // Queues the held routes' sums into hm.moe_out: from the tier's slots, whose fills are queued already.
    static void routed_held(WindowStream& stream, const MoeHotTier& tier, const HostMoeSegment& hm, const std::vector<RoutedFfnRoute>& held)
    {
        const auto* slots = static_cast<const std::uint8_t*>(ggml_backend_buffer_get_base(tier.buffer));
        RoutedFfnStacks stacks;
        for (int part = 0; part < 3; ++part)
        {
            stacks.w[part] = slots + tier.offset[part];
            stacks.stride[part] = tier.stride[part];
            stacks.type[part] = tier.type[part];
        }
        stacks.hidden = hm.hidden;
        stacks.n_ff = hm.n_ff;
        stacks.limit = hm.swiglu_limit;
        cuda_routed_ffn_sums(g_backend, stacks, static_cast<const float*>(hm.moe_in->data), held, static_cast<float*>(hm.moe_out->data),
            hm.seq_len, ggml_backend_buffer_get_base(stream.work));
    }

    // One try of moe_pinned_window_stream. `no_memory`: the device lacked the room for the span's buffers. `also`: the routes the
    // tier's slots hold, computed here too, in front of the streamed ones (null: the graph's tier part computes them).
    static bool stream_span(WindowStream& stream, MoeHotTier& tier, const HostMoeSegment& hm, const std::int32_t* ids, const float* weights,
        const std::uint8_t* pad, int cold_used, const HostMoeSegment* following, const std::vector<RoutedFfnRoute>* also, bool& no_memory)
    {
        const int T = hm.seq_len, hidden = hm.hidden;
        MoeHostPlaces& places = *tier.places;
        const auto t0 = std::chrono::steady_clock::now();
        const bool parts = span_parts_timing();
        enum { kGraph, kHeld, kPlan, kRead, kCopy, kProducts, kSum, kParts };
        double part_ms[kParts] = {};
        auto since = t0;
        auto lap = [&](int part) {
            if (!parts) return;
            const auto now = std::chrono::steady_clock::now();
            part_ms[part] += std::chrono::duration<double, std::milli>(now - since).count();
            since = now;
        };
        if (parts) sync_backend(g_backend);   // what the step's graph queued before the span
        lap(kGraph);
        auto fail = [&](const char* why) {
            set_last_error(std::string("MoE pinned window: ") + why + " (layer " + std::to_string(hm.layer) + ").");
            return false;
        };

        // The span's routes in row order, and its experts in place order (neighbours copy as one run).
        struct Route { std::int32_t expert, row; float weight; };
        static thread_local std::vector<Route> routes;
        static thread_local std::vector<std::int32_t> row_routes;   // [T, cold_used]: a row's k-th route, or the zero row
        static thread_local std::vector<int> packed, index_of;       // the experts to copy now; an expert's index there
        routes.clear();
        packed.clear();
        index_of.assign(static_cast<std::size_t>(tier.num_experts), -1);
        bool from_file = false;
        row_routes.assign(static_cast<std::size_t>(T) * cold_used, -1);
        int deepest = 0;
        for (int r = 0; r < T; ++r)
        {
            int k = 0;
            for (int j = 0; j < cold_used; ++j)
            {
                const std::size_t i = static_cast<std::size_t>(r) * cold_used + j;
                if (pad != nullptr && pad[i]) continue;
                const int e = ids[i];
                if (places.place_of[static_cast<std::size_t>(e)] < 0)
                {
                    if (!places.spills) return fail("a missed expert has no host copy");
                    from_file = true;
                }
                if (index_of[static_cast<std::size_t>(e)] < 0) { index_of[static_cast<std::size_t>(e)] = 0; packed.push_back(e); }
                row_routes[static_cast<std::size_t>(k++) * T + r] = static_cast<std::int32_t>(routes.size());
                routes.push_back({ e, r, weights[i] });
            }
            deepest = std::max(deepest, k);
        }
        if (routes.empty()) return fail("a span with no routes");
        // The experts the places hold first, then the file's, each in their own order.
        std::sort(packed.begin(), packed.end(), [&](int a, int b) {
            const std::int32_t pa = places.place_of[static_cast<std::size_t>(a)], pb = places.place_of[static_cast<std::size_t>(b)];
            return (pa < 0) != (pb < 0) ? pb < 0 : pa != pb ? pa < pb : a < b;
        });
        const int R = static_cast<int>(routes.size()), N = static_cast<int>(packed.size());
        const int held = static_cast<int>(std::partition_point(packed.begin(), packed.end(),
            [&](int e) { return places.place_of[static_cast<std::size_t>(e)] >= 0; }) - packed.begin());

        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(g_backend);
        const std::size_t align = std::max<std::size_t>(ggml_backend_buft_get_alignment(buft), 256);

        // Two halves of staging, each a group's three stacks at their tensors' allocation sizes (ggml-cuda pads a quantized
        // tensor's last row, zeroed when the tensor is bound). A device short of room streams smaller groups.
        ContextHandle fixed(ggml_init({ ggml_tensor_overhead() * 64 + 1024, nullptr, true }));
        if (fixed.value == nullptr) return fail("context");
        const std::size_t expert_bytes = tier.stride[0] + tier.stride[1] + tier.stride[2];
        const std::size_t half_bytes = stream.half_limit > 0 ? std::min(stream.half_limit, g_stream_half.load()) : g_stream_half.load();
        int group = std::max(1, std::min(N, static_cast<int>(std::max<std::size_t>(1, half_bytes / expert_bytes))));
        auto stack = [&](ggml_context* ctx, int part, int experts) {
            return ggml_new_tensor_3d(ctx, static_cast<ggml_type>(tier.type[part]), part == 2 ? hm.n_ff : hidden,
                part == 2 ? hidden : hm.n_ff, experts);
        };
        const bool kernels = routed_kernels(tier, hm);
        if (also != nullptr && !kernels) return fail("no kernels for the held routes");
        std::size_t offset[3] = {}, half = 0;
        auto size_half = [&](int experts) {
            half = 0;
            for (int part = 0; part < 3; ++part)
            {
                offset[part] = half;
                half += align_up(ggml_backend_buft_get_alloc_size(buft, stack(fixed.value, part, experts)), align);
            }
        };
        size_half(group);

        // The file's experts: those read ahead of this span keep their cells, what else is in the cells makes room, and the
        // span's order is those that landed, those on their way, those still to read.
        static thread_local std::vector<int> cell_of;   // an expert's cell
        cell_of.assign(static_cast<std::size_t>(tier.num_experts), -1);
        if (from_file)
        {
            if (!open_cells(stream, places, 2 * group, /*idle=*/true)) return fail("the host could not allocate the file experts' cells");
            for (std::size_t c = 0; c < stream.cells.size(); ++c)
            {
                WindowStream::Cell& cell = stream.cells[c];
                if (cell.expert < 0) continue;
                const auto e = static_cast<std::size_t>(cell.expert);
                if (cell.places != places.id || index_of[e] < 0 || places.place_of[e] >= 0) { stream.release_cell(cell); continue; }
                cell_of[e] = static_cast<int>(c);
                file_batch_hurry(*cell.batch);
                g_window_counters[10].fetch_add(1, std::memory_order_relaxed);
            }
            auto stage_of = [&](int e) {
                const int c = cell_of[static_cast<std::size_t>(e)];
                return c < 0 ? 2 : file_batch_ended(*stream.cells[static_cast<std::size_t>(c)].batch) ? 0 : 1;
            };
            static thread_local std::vector<int> landed;   // (a read may land while they are sorted)
            landed.assign(static_cast<std::size_t>(tier.num_experts), 0);
            for (int i = held; i < N; ++i) landed[static_cast<std::size_t>(packed[static_cast<std::size_t>(i)])] = stage_of(packed[static_cast<std::size_t>(i)]);
            std::stable_sort(packed.begin() + held, packed.end(),
                [&](int a, int b) { return landed[static_cast<std::size_t>(a)] < landed[static_cast<std::size_t>(b)]; });
        }
        stream.ahead.places = 0;
        for (std::size_t i = 0; i < packed.size(); ++i) index_of[static_cast<std::size_t>(packed[i])] = static_cast<int>(i);

        while (host_moe_seam_fault(kSeamFaultStagingAlloc) || !device_buffer(g_backend, stream.staging, stream.staging_size, 2 * half))
        {
            if (group <= 1) return fail("the device could not allocate the staging");
            size_half(group = std::max(1, group / 2));
        }
        ggml_tensor* rows_t = ggml_new_tensor_2d(fixed.value, GGML_TYPE_F32, hidden, static_cast<std::int64_t>(R) + 1 + kStreamMinRoutes);
        if (!device_buffer(g_backend, stream.rows, stream.rows_size, align_up(ggml_backend_buft_get_alloc_size(buft, rows_t), align))
            || ggml_backend_tensor_alloc(stream.rows, rows_t, ggml_backend_buffer_get_base(stream.rows)) != GGML_STATUS_SUCCESS)
        {
            no_memory = true;
            return fail("the device could not allocate the routes' rows");
        }
        if (kernels && !routed_work(stream, hm, deepest, also != nullptr))
        {
            no_memory = true;
            return fail("the device could not allocate the kernels' memory");
        }
        ggml_backend_tensor_memset(rows_t, 0, static_cast<std::size_t>(R) * rows_t->nb[1], rows_t->nb[1]);   // row R: zeros

        auto* staging = static_cast<std::uint8_t*>(ggml_backend_buffer_get_base(stream.staging));
        // The groups: runs of `packed`, those from the places before those from the file.
        struct Group { int first, count; bool file; };
        static thread_local std::vector<Group> groups;
        static thread_local std::vector<int> group_of;   // an expert's group
        static thread_local std::vector<std::vector<int>> group_routes;
        groups.clear();
        group_of.resize(static_cast<std::size_t>(tier.num_experts));
        int file_groups = 0;
        for (int first = 0; first < N;)
        {
            const int count = std::min(group, (first < held ? held : N) - first);
            for (int i = first; i < first + count; ++i) group_of[static_cast<std::size_t>(packed[static_cast<std::size_t>(i)])] = static_cast<int>(groups.size());
            groups.push_back({ first, count, first >= held });
            file_groups += first >= held ? 1 : 0;
            first += count;
        }
        const int held_groups = static_cast<int>(groups.size()) - file_groups;

        // The file's experts are read into the cells, in the span's order, as the groups computed before them leave theirs; then
        // the next span's likely ones (`following`) into what is free.
        int unread = held;
        auto read_on = [&] {
            for (; unread < N; ++unread)
            {
                const int e = packed[static_cast<std::size_t>(unread)];
                int& cell = cell_of[static_cast<std::size_t>(e)];
                if (cell < 0 && (cell = read_to_cell(stream, places, e, /*background=*/false)) < 0) return;
            }
            if (following != nullptr) span_ahead(stream, *following->hot_tier, following->seq_len, following->n_used);
        };
        auto cell_for = [&](int i) -> WindowStream::Cell& {
            return stream.cells[static_cast<std::size_t>(cell_of[static_cast<std::size_t>(packed[static_cast<std::size_t>(i)])])];
        };
        auto group_landed = [&](const Group& g) {
            for (int i = g.first; i < g.first + g.count; ++i)
                if (cell_of[static_cast<std::size_t>(packed[static_cast<std::size_t>(i)])] < 0 || !file_batch_ended(*cell_for(i).batch)) return false;
            return true;
        };
        // The device has the group's bytes: its cells are free.
        auto leave_cells = [&](const Group& g) {
            for (int i = g.first; g.file && i < g.first + g.count; ++i) stream.release_cell(cell_for(i));
        };

        // The stacks of each half, bound anew for every group (the contexts outlive the copies queued on their tensors).
        std::unique_ptr<ContextHandle> stack_ctx[2];
        ggml_tensor* stacks[2][3] = {};
        // Queues group `g`'s copy into device half `h`; null, or what failed.
        auto upload = [&](int g, int h) -> const char* {
            const Group& run = groups[static_cast<std::size_t>(g)];
            const int first = run.first, n = run.count;
            if (run.file)
            {
                bool landed = !host_moe_seam_fault(kSeamFaultFileRead);
                lap(kPlan);
                for (int i = first; i < first + n; ++i) landed &= file_batch_wait(*cell_for(i).batch);
                lap(kRead);
                if (!landed) return "reading the file's experts failed";
            }
            if (stream.computing[h]) ggml_backend_event_wait(stream.uploader, stream.computed[h]);   // the half's last group
            stream.computing[h] = false;
            stack_ctx[h] = std::make_unique<ContextHandle>(ggml_init({ ggml_tensor_overhead() * 4 + 256, nullptr, true }));
            if (stack_ctx[h]->value == nullptr) return "graph context";
            for (int part = 0; part < 3; ++part)
            {
                ggml_tensor*& w = stacks[h][part];
                w = stack(stack_ctx[h]->value, part, n);
                if (w == nullptr || ggml_backend_tensor_alloc(stream.staging, w, staging + h * half + offset[part]) != GGML_STATUS_SUCCESS)
                    return "binding a group's stacks";
                for (int i = 0; run.file && i < n; ++i)
                {
                    const int e = packed[static_cast<std::size_t>(first + i)];
                    ggml_backend_tensor_set_async(stream.uploader, w, cell_at(stream, static_cast<std::size_t>(cell_of[static_cast<std::size_t>(e)]))
                        + cell_part(places, part, e), static_cast<std::size_t>(i) * tier.stride[part], tier.stride[part]);
                }
                if (run.file) continue;
                for (int i = 0; i < n;)
                {
                    int end = i + 1;
                    const int from = places.place_of[static_cast<std::size_t>(packed[first + i])];
                    while (end < n && places.place_of[static_cast<std::size_t>(packed[first + end])] == from + (end - i)) ++end;
                    ggml_backend_tensor_set_async(stream.uploader, w, places.base[part] + static_cast<std::size_t>(from) * places.stride[part],
                        static_cast<std::size_t>(i) * tier.stride[part], static_cast<std::size_t>(end - i) * tier.stride[part]);
                    i = end;
                }
            }
            ggml_backend_event_record(stream.uploaded[h], stream.uploader);
            return nullptr;
        };
        // Nothing of this call may stay queued against its buffers when it fails.
        auto abandon = [&](const char* why) {
            sync_backend(stream.uploader);
            sync_backend(g_backend);
            stream.computing[0] = stream.computing[1] = false;
            for (WindowStream::Cell& cell : stream.cells) stream.release_cell(cell);
            stream.ahead.places = 0;
            return fail(why);
        };

        group_routes.resize(std::max(groups.size(), group_routes.size()));
        for (std::size_t g = 0; g < groups.size(); ++g) group_routes[g].clear();
        for (int i = 0; i < R; ++i)
            group_routes[static_cast<std::size_t>(group_of[static_cast<std::size_t>(routes[static_cast<std::size_t>(i)].expert)])].push_back(i);

        // The group to upload next: a file group once it is read, one from the places meanwhile. -1: none is ready (or left).
        int next_held = 0, next_file = 0;
        auto pick = [&](bool wait) {
            if (next_file < file_groups
                && (group_landed(groups[static_cast<std::size_t>(held_groups + next_file)]) || (wait && next_held == held_groups)))
                return held_groups + next_file++;
            return next_held < held_groups ? next_held++ : -1;
        };
        std::vector<std::int32_t> from_rows, to_rows, experts;
        std::vector<float> route_weights;
        std::vector<RoutedFfnRoute> kernel_routes;
        read_on();
        int now = pick(true);
        if (const char* why = upload(now, 0)) return abandon(why);
        lap(kPlan);
        if (also != nullptr)
        {
            routed_held(stream, tier, hm, *also);   // beside the first group's copy
            if (parts) sync_backend(g_backend);
            lap(kHeld);
        }
        for (int done = 0; now >= 0; ++done)
        {
            // The next group's copy runs beside this group's products: its half's last group has been computed. A file group
            // that is still being read is waited for after them.
            int next = pick(false);
            if (next >= 0)
                if (const char* why = upload(next, (done + 1) % 2)) return abandon(why);
            ggml_backend_event_wait(g_backend, stream.uploaded[done % 2]);
            if (parts)
            {
                lap(kPlan);
                ggml_backend_event_synchronize(stream.uploaded[done % 2]);
                lap(kCopy);
            }
            const std::vector<int>& list = group_routes[static_cast<std::size_t>(now)];
            const int first = groups[static_cast<std::size_t>(now)].first;
            if (kernels)
            {
                RoutedFfnStacks w;
                for (int part = 0; part < 3; ++part)
                {
                    w.w[part] = staging + (done % 2) * half + offset[part];
                    w.stride[part] = tier.stride[part];
                    w.type[part] = tier.type[part];
                }
                w.hidden = hidden;
                w.n_ff = hm.n_ff;
                w.limit = hm.swiglu_limit;
                kernel_routes.clear();
                for (int i : list)
                {
                    const Route& route = routes[static_cast<std::size_t>(i)];
                    kernel_routes.push_back({ index_of[static_cast<std::size_t>(route.expert)] - first, route.row, i, route.weight });
                }
                cuda_routed_ffn_rows(g_backend, w, static_cast<const float*>(hm.moe_in->data), kernel_routes, static_cast<float*>(rows_t->data),
                    ggml_backend_buffer_get_base(stream.work));
                ggml_backend_event_record(stream.computed[done % 2], g_backend);
                stream.computing[done % 2] = true;
                if (parts) sync_backend(g_backend);
                lap(kProducts);
                // The host goes on while the device computes: the cells need the copy alone, the half waits for the kernels (upload).
                if (groups[static_cast<std::size_t>(now)].file) ggml_backend_event_synchronize(stream.uploaded[done % 2]);
                leave_cells(groups[static_cast<std::size_t>(now)]);
                read_on();
                if (next < 0 && (next = pick(true)) >= 0)
                    if (const char* why = upload(next, (done + 1) % 2)) return abandon(why);
                now = next;
                continue;
            }
            const int n = static_cast<int>(list.size()), padded = std::max(n, kStreamMinRoutes);
            from_rows.resize(static_cast<std::size_t>(padded));
            to_rows.resize(static_cast<std::size_t>(padded));
            experts.resize(static_cast<std::size_t>(padded));
            route_weights.assign(static_cast<std::size_t>(padded), 0.0f);
            for (int j = 0; j < padded; ++j)
            {
                const Route& route = routes[static_cast<std::size_t>(list[static_cast<std::size_t>(j < n ? j : 0)])];
                from_rows[static_cast<std::size_t>(j)] = route.row;
                experts[static_cast<std::size_t>(j)] = index_of[static_cast<std::size_t>(route.expert)] - first;
                to_rows[static_cast<std::size_t>(j)] = j < n ? list[static_cast<std::size_t>(j)] : R + 1 + (j - n);
                if (j < n) route_weights[static_cast<std::size_t>(j)] = route.weight;
            }
            PooledContextHandle context;
            if (!context.init(ggml_tensor_overhead() * 48 + ggml_graph_overhead_custom(64, false) + 4096)) return abandon("graph context");
            ggml_context* ctx = context.value;
            ggml_tensor* x = alias_rows(ctx, hm.moe_in, hidden, T);
            if (x == nullptr) return abandon("binding the span's input");
            ggml_tensor* from_t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, padded);
            ggml_tensor* expert_t = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, padded);
            ggml_tensor* weight_t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 1, padded);
            ggml_tensor* to_t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, padded);
            for (ggml_tensor* t : { from_t, expert_t, weight_t, to_t }) { ggml_set_input(t); ggml_set_output(t); }
            ggml_tensor* const* w = stacks[done % 2];
            ggml_tensor* cur = ggml_reshape_3d(ctx, ggml_get_rows(ctx, x, from_t), hidden, 1, padded);
            ggml_tensor* gate = tsg_mul_mat_id(ctx, w[0], cur, expert_t);
            ggml_tensor* up = tsg_mul_mat_id(ctx, w[1], cur, expert_t);
            if (hm.swiglu_limit > 0.0f)
            {
                gate = ggml_clamp(ctx, gate, -INFINITY, hm.swiglu_limit);
                up = ggml_clamp(ctx, up, -hm.swiglu_limit, hm.swiglu_limit);
            }
            ggml_tensor* act = ggml_swiglu_split(ctx, gate, up);
            ggml_tensor* down = activation_may_pass_half(false, hm.swiglu_limit) ? unnormalized_mul_mat_id(ctx, w[2], act, expert_t)
                : tsg_mul_mat_id(ctx, w[2], act, expert_t);
            ggml_tensor* written = ggml_set_rows(ctx, rows_t, ggml_reshape_2d(ctx, ggml_mul(ctx, down, weight_t), hidden, padded), to_t);
            ggml_set_output(written);
            ggml_cgraph* graph = ggml_new_graph_custom(ctx, 64, false);
            ggml_build_forward_expand(graph, written);
            if (!alloc_graph_moe_stream_gallocr(graph)) { no_memory = true; return abandon("a group's graph has no device memory"); }
            const std::size_t count = static_cast<std::size_t>(padded);
            ggml_backend_tensor_set(from_t, from_rows.data(), 0, count * sizeof(std::int32_t));
            ggml_backend_tensor_set(expert_t, experts.data(), 0, count * sizeof(std::int32_t));
            ggml_backend_tensor_set(weight_t, route_weights.data(), 0, count * sizeof(float));
            ggml_backend_tensor_set(to_t, to_rows.data(), 0, count * sizeof(std::int32_t));
            lap(kPlan);
            if (compute_graph(g_backend, graph) != GGML_STATUS_SUCCESS) return abandon("a group's compute failed");
            if (parts) sync_backend(g_backend);
            lap(kProducts);
            leave_cells(groups[static_cast<std::size_t>(now)]);
            read_on();
            if (next < 0 && (next = pick(true)) >= 0)
                if (const char* why = upload(next, (done + 1) % 2)) return abandon(why);
            now = next;
        }

        // moe_out: a row's routes added in route order, as the host sums them (the zero row past its last).
        if (kernels)
        {
            cuda_routed_ffn_fold(g_backend, static_cast<const float*>(rows_t->data), hidden, row_routes.data(), deepest, T,
                static_cast<float*>(hm.moe_out->data), /*add=*/also != nullptr, ggml_backend_buffer_get_base(stream.work));
            lap(kPlan);
            sync_backend(g_backend);
            stream.computing[0] = stream.computing[1] = false;
            lap(kSum);
        }
        else
        {
            PooledContextHandle context;
            if (!context.init(ggml_tensor_overhead() * (4 * static_cast<std::size_t>(deepest) + 8) + ggml_graph_overhead_custom(128, false) + 4096))
                return abandon("graph context");
            ggml_context* ctx = context.value;
            ggml_tensor* out = alias_rows(ctx, hm.moe_out, hidden, T);
            if (out == nullptr) return abandon("binding the span's output");
            for (std::size_t i = 0; i < static_cast<std::size_t>(T) * deepest; ++i) if (row_routes[i] < 0) row_routes[i] = R;
            ggml_tensor* picks = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, T, deepest);
            ggml_set_input(picks);
            ggml_set_output(picks);
            ggml_tensor* sum = nullptr;
            for (int k = 0; k < deepest; ++k)
            {
                ggml_tensor* pick = ggml_get_rows(ctx, rows_t, ggml_view_1d(ctx, picks, T, static_cast<std::size_t>(k) * picks->nb[1]));
                sum = sum == nullptr ? pick : ggml_add(ctx, sum, pick);
            }
            ggml_tensor* copied = ggml_cpy(ctx, sum, out);
            ggml_set_output(copied);
            ggml_cgraph* graph = ggml_new_graph_custom(ctx, 128, false);
            ggml_build_forward_expand(graph, copied);
            if (!alloc_graph_moe_stream_gallocr(graph)) { no_memory = true; return abandon("the sum's graph has no device memory"); }
            ggml_backend_tensor_set(picks, row_routes.data(), 0, static_cast<std::size_t>(T) * deepest * sizeof(std::int32_t));
            lap(kPlan);
            if (compute_graph(g_backend, graph) != GGML_STATUS_SUCCESS) return abandon("the sum's compute failed");
            if (parts) sync_backend(g_backend);
            lap(kSum);
        }
        g_window_counters[2].fetch_add(1, std::memory_order_relaxed);
        g_window_counters[3].fetch_add(N, std::memory_order_relaxed);
        g_window_counters[4].fetch_add(static_cast<long long>(N * expert_bytes), std::memory_order_relaxed);
        g_window_counters[6].fetch_add(N - held, std::memory_order_relaxed);
        stream.last_rows = T;
        stream.last_reads = N - held;
        if (window_timing())
        {
            std::fprintf(stderr, "[HOSTMOE-PINNED] layer=%d rows=%d routes=%d experts=%d (%d from the file) %.1f MiB in %d groups, %.1f ms\n",
                hm.layer, T, R, N, N - held, N * expert_bytes / 1048576.0, static_cast<int>(groups.size()),
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            if (parts)
                std::fprintf(stderr, "[HOSTMOE-PINNED-PARTS] layer=%d rows=%d graph %.1f + held %.1f + plan %.1f + file %.1f + copies %.1f + products %.1f "
                    "+ sum %.1f ms\n", hm.layer, T, part_ms[kGraph], part_ms[kHeld], part_ms[kPlan], part_ms[kRead], part_ms[kCopy], part_ms[kProducts], part_ms[kSum]);
            std::fflush(stderr);
        }
        return true;
    }

    static bool stream_or_smaller(MoeHotTier& tier, const HostMoeSegment& hm, const std::int32_t* ids, const float* weights,
        const std::uint8_t* pad, int cold_used, const HostMoeSegment* following, const std::vector<RoutedFfnRoute>* also)
    {
        WindowStream& stream = g_stream[g_active_rank];
        std::lock_guard<std::mutex> lock(stream.mutex);
        if (!stream.open(g_backend))
        {
            set_last_error("MoE pinned window: no second stream on the device (layer " + std::to_string(hm.layer) + ").");
            return false;
        }
        const std::size_t expert_bytes = tier.stride[0] + tier.stride[1] + tier.stride[2];
        for (;;)
        {
            bool no_memory = false;
            if (cold_used > 0)
            {
                if (stream_span(stream, tier, hm, ids, weights, pad, cold_used, following, also, no_memory)) return true;
            }
            else if (routed_work(stream, hm, 0, true))   // every route is held
            {
                routed_held(stream, tier, hm, *also);
                sync_backend(g_backend);
                return true;
            }
            else
            {
                no_memory = true;
                set_last_error("MoE pinned window: the device could not allocate the kernels' memory (layer " + std::to_string(hm.layer) + ").");
            }
            // A device short of room for the routes' rows or a group's graph beside the staging: the span starts over in groups
            // half as large, and the next ones keep to them (moe_out takes the held routes' sums first, whole, and the streamed
            // ones' last, so nothing of the first try is left).
            // DeepSeek V4.1 Flash 1214 over 24 GB devices: the host took minutes over a 4096-row step's spans instead.
            const std::size_t half = std::max(expert_bytes, (stream.half_limit > 0 ? std::min(stream.half_limit, g_stream_half.load()) : g_stream_half.load()));
            if (!no_memory || half <= expert_bytes) return false;
            stream.release_device();
            stream.half_limit = half / 2;
        }
    }

    bool moe_pinned_window_stream(MoeHotTier& tier, const HostMoeSegment& hm, const std::int32_t* ids, const float* weights,
        const std::uint8_t* pad, int cold_used, const HostMoeSegment* following)
    {
        return stream_or_smaller(tier, hm, ids, weights, pad, cold_used, following, nullptr);
    }

    bool moe_pinned_window_takes_span(const MoeHotTier& tier, const HostMoeSegment& hm)
    {
        return moe_pinned_window_streams(tier, hm) && host_moe_tier_takes_prompt(tier, hm) && routed_kernels(tier, hm)
            && tier.type[0] == hm.gate_type && tier.type[1] == hm.up_type && tier.type[2] == hm.down_type;
    }

    bool moe_pinned_window_span(MoeHotTier& tier, const HostMoeSegment& hm, const std::int32_t* ids, const float* weights,
        const std::int32_t* cold_ids, const float* cold_weights, const std::uint8_t* cold_pad, int cold_used, const HostMoeSegment* following)
    {
        static thread_local std::vector<RoutedFfnRoute> held;
        held.clear();
        for (int r = 0; r < hm.seq_len; ++r)
            for (int k = 0; k < hm.n_used; ++k)
            {
                const std::size_t i = static_cast<std::size_t>(r) * hm.n_used + k;
                if (const int slot = tier.slot_of[static_cast<std::size_t>(ids[i])]; slot >= 0) held.push_back({ slot, r, 0, weights[i] });
            }
        if (!stream_or_smaller(tier, hm, cold_ids, cold_weights, cold_pad, cold_used, following, &held)) return false;
        g_window_counters[11].fetch_add(1, std::memory_order_relaxed);
        return true;
    }
}

// Packs the first `packed` of `experts` (most-routed first; the ones the tier's fixed slots will not hold) of the layer whose
// stacks are mapped at gate / up / down into page-locked host memory, for the tier registered next for the same gate (TSGgml_MoeHotTierRegister with a window). The file's pages are dropped from
// the page cache once read (drop_source): the copies replace them. profiled: a routing profile chose the tier's fixed experts
// (they start warm in the window's exchange; otherwise any routed expert outranks them). Returns the bytes packed, 0 where the backend has no such
// window or the host could not lock the memory (nothing is kept). packed < count: the other experts stay in the file, whose
// reads the places then cache (0 where the mapping's file is not known).
TSG_EXPORT long long TSGgml_MoeHostPlacesPack(void* gate, void* up, void* down, long long gate_bytes, long long up_bytes,
    long long down_bytes, int num_experts, const int* experts, int count, int packed, int profiled, int drop_source)
{
    using namespace tsg;
    try
    {
        if (g_backend == nullptr || !moe_pinned_window_enabled()) return 0;
        const long long bytes[3] = { gate_bytes, up_bytes, down_bytes };
        const void* source[3] = { gate, up, down };
        if (experts == nullptr || count <= 0 || num_experts <= 0 || count > num_experts || packed <= 0 || packed > count)
        {
            set_last_error("MoE host places: invalid expert list.");
            return 0;
        }
        for (int part = 0; part < 3; ++part)
            if (source[part] == nullptr || bytes[part] <= 0 || bytes[part] % num_experts != 0)
            {
                set_last_error("MoE host places: a stack is not whole experts.");
                return 0;
            }
        auto places = std::make_shared<MoeHostPlaces>();
        static std::atomic<std::uint64_t> s_places{ 0 };
        places->id = ++s_places;
        places->num_experts = num_experts;
        places->profiled = profiled != 0;
        places->place_of.assign(static_cast<std::size_t>(num_experts), -1);
        places->order.assign(experts, experts + packed);
        places->ranking.assign(experts, experts + count);
        places->owner_of = places->order;
        // The least routed are the first to make room.
        places->clock = static_cast<std::uint64_t>(packed);
        for (int i = 0; i < packed; ++i) places->used.push_back(static_cast<std::uint64_t>(packed - i));
        places->reading.resize(static_cast<std::size_t>(packed));
        places->spills = packed < count;
        bool from_file = true;
        for (int part = 0; part < 3; ++part)
        {
            const auto [fd, file_at] = moe_mapped_source(source[part]);
            places->file[part] = batch_file_open(fd);
            places->file_at[part] = file_at;
            from_file &= places->file[part] != nullptr;
        }
        if (places->spills && !from_file)
        {
            set_last_error("MoE host places: the experts the host has no room for cannot be read from the file.");
            return 0;
        }
        std::size_t offset[3], total = 0;
        for (int part = 0; part < 3; ++part)
        {
            places->stride[part] = static_cast<std::size_t>(bytes[part]) / num_experts;
            offset[part] = total = align_up(total, 4096);
            total += places->stride[part] * static_cast<std::size_t>(packed);
        }
        std::vector<bool> seen(static_cast<std::size_t>(num_experts), false);
        for (int i = 0; i < count; ++i)
        {
            const int e = experts[i];
            if (e < 0 || e >= num_experts || seen[static_cast<std::size_t>(e)])
            {
                set_last_error("MoE host places: expert list has an out-of-range or repeated id.");
                return 0;
            }
            seen[static_cast<std::size_t>(e)] = true;
            if (i < packed) places->place_of[static_cast<std::size_t>(e)] = i;
        }
        ggml_backend_dev_t dev = ggml_backend_get_device(g_backend);
        ggml_backend_buffer_type_t host = dev != nullptr ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
        if (host != nullptr && !host_moe_seam_fault(kSeamFaultPinnedUnavailable)) places->buffer = ggml_backend_buft_alloc_buffer(host, total);
        // (ggml-cuda answers a refused lock with ordinary memory, which the device would copy through the driver's staging.)
        if (places->buffer == nullptr || ggml_backend_buffer_get_type(places->buffer) != host)
        {
            set_last_error("MoE host places: the host could not page-lock the copies.");
            return 0;
        }
        auto* base = static_cast<std::uint8_t*>(ggml_backend_buffer_get_base(places->buffer));
        for (int part = 0; part < 3; ++part) places->base[part] = base + offset[part];

        const auto keep = [&] {
            std::lock_guard<std::mutex> lock(g_places_mutex);
            g_places[gate] = std::move(places);
            return static_cast<long long>(total);
        };
        // Straight from the file, around the page cache: a load's copies are most of the host's memory, and the cache's pages of
        // the same bytes had to be reclaimed to make room for them.
        if (from_file)
        {
            std::vector<FileRead> reads;
            reads.reserve(3 * static_cast<std::size_t>(packed));
            for (int i = 0; i < packed; ++i)
            {
                std::uint8_t* to[3];
                for (int part = 0; part < 3; ++part) to[part] = places->base[part] + static_cast<std::size_t>(i) * places->stride[part];
                add_file_reads(reads, *places, experts[i], to);
            }
            if (file_batch_wait(*file_batch_start(std::move(reads)))) return keep();
            if (places->spills)
            {
                set_last_error("MoE host places: reading the experts from the file failed.");
                return 0;
            }
        }
        constexpr std::size_t kChunk = std::size_t(4) << 20;
        struct Chunk { const std::uint8_t* from; std::uint8_t* to; std::size_t n; int fd; std::uint64_t at; };
        std::vector<Chunk> chunks;
        for (int part = 0; part < 3; ++part)
        {
            const auto [fd, file_at] = moe_mapped_source(source[part]);
            for (int i = 0; i < packed; ++i)
            {
                const std::size_t rel = static_cast<std::size_t>(experts[i]) * places->stride[part];
                std::uint8_t* to = places->base[part] + static_cast<std::size_t>(i) * places->stride[part];
                for (std::size_t o = 0; o < places->stride[part]; o += kChunk)
                    chunks.push_back({ static_cast<const std::uint8_t*>(source[part]) + rel + o, to + o,
                        std::min(kChunk, places->stride[part] - o), fd, file_at + rel + o });
            }
        }
        static tsg_dsv41::engram_io_pool s_pool(16);
        s_pool.run(chunks.size(), [&](std::size_t k) {
            const Chunk& c = chunks[k];
#if defined(__linux__)
            if (c.fd >= 0)
            {
                std::size_t done = 0;
                while (done < c.n)
                {
                    const ssize_t got = pread(c.fd, c.to + done, c.n - done, static_cast<off_t>(c.at + done));
                    if (got <= 0) break;
                    done += static_cast<std::size_t>(got);
                }
                if (done == c.n)
                {
                    if (drop_source != 0) (void)posix_fadvise(c.fd, static_cast<off_t>(c.at), static_cast<off_t>(c.n), POSIX_FADV_DONTNEED);
                    return;
                }
            }
#endif
            std::memcpy(c.to, c.from, c.n);
        });
        return keep();
    }
    catch (const std::exception& e)
    {
        set_last_error(std::string("MoE host places: ") + e.what());
        return 0;
    }
}

// Process totals: [0] experts copied into window slots, [1] role exchanges, [2] prompt spans streamed from the places, [3] the
// experts they copied, [4] their bytes; the experts read from the file, no place holding them, [5] for steps, [6] for spans;
// [7] read ahead of steps, [8] those the step routed to; [9] read ahead of spans, [10] those the span routed to; [11] spans whose
// every route the routed-expert kernels computed (tsg_routed_ffn.h).
TSG_EXPORT void TSGgml_MoePinnedWindowCounters(long long* counters12)
{
    if (counters12 == nullptr) return;
    for (int i = 0; i < 12; ++i) counters12[i] = tsg::g_window_counters[i].load(std::memory_order_relaxed);
}

// Tests: a span's staging, in bytes a half; negative restores the default.
TSG_EXPORT void TSGgml_MoePinnedWindowSetStaging(long long half_bytes)
{
    tsg::g_stream_half = half_bytes >= 0 ? static_cast<std::size_t>(half_bytes) : std::size_t(256) << 20;
}
