// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace tsg
{
    class FileBatch;

    // The slots a prompt span's cold experts are read into and computed from (ggml_ops_moe_hot_tier.cpp, the prompt conveyor on
    // unified memory): a ring over one buffer the host writes and the accelerator reads. Experts take the slots in the order
    // they are asked for, and a thread starts each one's reads as soon as its slot is free: once the pass that computed the
    // slot's last expert has ended, or at once where nobody wants that expert any more. So the next layer's experts are asked
    // for as soon as this layer's are, and their reads follow without a gap while the accelerator is still at work.
    // Splash (incoai/splash, Apache-2.0, runtime/model/ExpertStore.cpp) keeps the drive busy the same way: one store of expert
    // slots for all layers, the next block's experts read while the block before computes.
    class PromptExpertStage
    {
    public:
        // One expert's stacks in the model's mapping: a slot holds them one after the other.
        struct Source { const void* from[3] = {}; std::size_t bytes[3] = {}; };
        // An accelerator pass that reads slots; its deleter releases it.
        using Pass = std::shared_ptr<void>;

        // `wait`: returns once a pass has ended.
        explicit PromptExpertStage(void (*wait)(void*)) : wait_(wait) {}
        ~PromptExpertStage();
        PromptExpertStage(const PromptExpertStage&) = delete;
        PromptExpertStage& operator=(const PromptExpertStage&) = delete;

        // Slots of `slot_bytes` at `base`. Nothing may be asked for or computing (settle).
        void open(std::uint8_t* base, std::size_t slot_bytes, int slots);
        int slots() const { return slots_; }
        std::size_t slot_bytes() const { return slot_bytes_; }

        // Asks for an expert; the ticket names it until it is dropped or computed.
        std::uint64_t ask(const Source& expert);
        int slot_of(std::uint64_t ticket) const { return static_cast<int>(ticket % static_cast<std::uint64_t>(slots_)); }
        // Nobody computes it: what is not read yet is not read.
        void drop(std::uint64_t ticket);
        bool ready(std::uint64_t ticket);
        // Returns once the slot holds the expert (false: its read failed). Only for a ticket less than slots() after the oldest
        // one neither dropped nor computed: a later one waits for that one's slot.
        bool wait(std::uint64_t ticket);
        // `pass` computes the tickets' experts: their slots are free once it has ended.
        void computed(const std::vector<std::uint64_t>& tickets, const Pass& pass);
        // Every ticket dropped or computed, returns once no read and no pass uses the slots.
        void settle();

    private:
        struct Entry
        {
            Source source;
            std::shared_ptr<FileBatch> batch;
            Pass pass;
            bool started = false, dropped = false;
            bool over() const { return dropped || pass != nullptr; }
        };
        const std::shared_ptr<Entry>& at(std::uint64_t ticket) { return entries_[static_cast<std::size_t>(ticket - first_)]; }
        void run();
        void start(std::unique_lock<std::mutex>& lock);

        void (*wait_)(void*);
        std::uint8_t* base_ = nullptr;
        std::size_t slot_bytes_ = 0;
        int slots_ = 0;
        std::mutex mutex_;
        std::condition_variable changed_;
        std::deque<std::shared_ptr<Entry>> entries_;    // tickets first_ ...: up to the oldest one still wanted
        std::uint64_t first_ = 0, next_ = 0;            // next_: the first ticket whose reads have not been started
        std::vector<std::shared_ptr<Entry>> holder_;    // per slot: the last expert whose reads were started there
        std::thread thread_;
        bool stop_ = false;
    };
}
