// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
#include "ggml_ops_moe_prompt_stage.h"

#include "ggml_ops_file_batches.h"
#include "ggml_ops_internal.h"

#include <algorithm>
#include <cstring>

namespace tsg
{
    PromptExpertStage::~PromptExpertStage()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        changed_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

    void PromptExpertStage::open(std::uint8_t* base, std::size_t slot_bytes, int slots)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        base_ = base;
        slot_bytes_ = slot_bytes;
        slots_ = slots;
        first_ = next_ = 0;
        entries_.clear();
        holder_.assign(static_cast<std::size_t>(slots), nullptr);
    }

    std::uint64_t PromptExpertStage::ask(const Source& expert)
    {
        std::uint64_t ticket;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            while (first_ < next_ && entries_.front()->over()) { entries_.pop_front(); ++first_; }
            entries_.push_back(std::make_shared<Entry>());
            entries_.back()->source = expert;
            ticket = first_ + entries_.size() - 1;
            if (!thread_.joinable()) thread_ = std::thread([this] { run(); });
        }
        changed_.notify_all();
        return ticket;
    }

    void PromptExpertStage::drop(std::uint64_t ticket)
    {
        std::shared_ptr<FileBatch> batch;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            Entry& e = *at(ticket);
            if (e.over()) return;
            e.dropped = true;
            batch = e.batch;
        }
        if (batch != nullptr) file_batch_drop(*batch);
        changed_.notify_all();
    }

    bool PromptExpertStage::ready(std::uint64_t ticket)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const Entry& e = *at(ticket);
        return e.started && (e.batch == nullptr || file_batch_ended(*e.batch));
    }

    bool PromptExpertStage::wait(std::uint64_t ticket)
    {
        std::shared_ptr<FileBatch> batch;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            const std::shared_ptr<Entry> e = at(ticket);
            changed_.wait(lock, [&] { return e->started; });
            batch = e->batch;
        }
        return batch == nullptr || file_batch_wait(*batch);
    }

    void PromptExpertStage::computed(const std::vector<std::uint64_t>& tickets, const Pass& pass)
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (std::uint64_t t : tickets) at(t)->pass = pass;
        }
        changed_.notify_all();
    }

    void PromptExpertStage::settle()
    {
        std::vector<std::shared_ptr<FileBatch>> batches;
        std::vector<Pass> passes;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            changed_.wait(lock, [&] { return next_ == first_ + entries_.size(); });
            for (const std::shared_ptr<Entry>& e : holder_)
            {
                if (e == nullptr) continue;
                if (e->batch != nullptr) batches.push_back(e->batch);
                if (e->pass != nullptr && (passes.empty() || passes.back() != e->pass)) passes.push_back(e->pass);
            }
        }
        for (const auto& b : batches) file_batch_cancel(*b);
        for (const Pass& p : passes) wait_(p.get());
    }

    void PromptExpertStage::run()
    {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;)
        {
            changed_.wait(lock, [&] { return stop_ || next_ < first_ + entries_.size(); });
            if (stop_) return;
            start(lock);
        }
    }

    // Starts the reads of ticket next_ once its slot is free.
    void PromptExpertStage::start(std::unique_lock<std::mutex>& lock)
    {
        const std::uint64_t ticket = next_;
        const std::shared_ptr<Entry> expert = at(ticket);
        std::shared_ptr<Entry>& holder = holder_[static_cast<std::size_t>(slot_of(ticket))];
        if (const std::shared_ptr<Entry> before = holder; before != nullptr && !expert->dropped)
        {
            changed_.wait(lock, [&] { return stop_ || before->over() || expert->dropped; });
            if (stop_) return;
            if (!expert->dropped)
            {
                lock.unlock();
                if (before->batch != nullptr) file_batch_cancel(*before->batch);   // (a dropped one's reads under way; a computed one's have ended)
                if (before->pass != nullptr) wait_(before->pass.get());
                lock.lock();
            }
        }
        if (!expert->dropped)
        {
            std::uint8_t* to = base_ + static_cast<std::size_t>(slot_of(ticket)) * slot_bytes_;
            lock.unlock();
            std::vector<FileRead> reads;
            for (int p = 0; p < 3; ++p)
            {
                const auto [fd, offset] = host_expert_io_source(expert->source.from[p], expert->source.bytes[p]);
                std::shared_ptr<BatchFile> file = fd >= 0 ? batch_file_open(fd) : nullptr;
                if (file != nullptr) reads.push_back({ std::move(file), offset, expert->source.bytes[p], to });
                else std::memcpy(to, expert->source.from[p], expert->source.bytes[p]);
                to += expert->source.bytes[p];
            }
            std::shared_ptr<FileBatch> batch = reads.empty() ? nullptr : file_batch_start(std::move(reads));
            lock.lock();
            expert->batch = batch;
            holder = expert;
            if (expert->dropped && batch != nullptr) file_batch_drop(*batch);
        }
        expert->started = true;
        ++next_;
        changed_.notify_all();
    }
}
