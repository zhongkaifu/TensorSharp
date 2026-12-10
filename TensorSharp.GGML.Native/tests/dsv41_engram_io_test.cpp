// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// tsg_dsv41::engram_io_pool, the bounded worker pool ggml_ops_moe.cpp faults
// mapped expert ranges in with and copies hot-tier experts on: every task runs
// exactly once, a throwing task fails run() without wedging the pool, concurrent
// submitters are serialized, warm() reads without writing, and blocked tasks
// overlap up to the pool's bound.
#include "../dsv41_engram_io.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

static void require(bool value, const char * message) {
    if (!value) { std::fprintf(stderr, "%s\n", message); std::exit(1); }
}
template<typename Function> static void expect_error(Function function) {
    bool caught = false;
    try { function(); } catch (const std::runtime_error &) { caught = true; }
    require(caught, "Expected an I/O pool error");
}

int main() {
    using tsg_dsv41::engram_io_pool;
    expect_error([] { engram_io_pool invalid(0); });
    expect_error([] { engram_io_pool invalid(33); });
    for (unsigned threads : {1, 2, 8, 16, 32}) {
        engram_io_pool pool(threads);
        for (size_t count : {size_t(1), size_t(3), size_t(24), size_t(257)}) {
            std::vector<std::atomic<int>> visits(count);
            for (auto & v : visits) v = 0;
            for (int repeat = 0; repeat < 10; ++repeat) pool.run(count, [&](size_t i) { ++visits[i]; });
            for (const auto & v : visits) require(v == 10, "Pool skipped or repeated a task");
        }
        for (size_t count : {size_t(24), size_t(72), size_t(129)}) {
            expect_error([&] { pool.run(count, [](size_t i) { if (i == 13) throw std::runtime_error("test"); }); });
            std::vector<std::atomic<int>> recovered(count);
            for (auto & visits : recovered) visits = 0;
            pool.run(count, [&](size_t i) { ++recovered[i]; });
            for (const auto & visits : recovered) require(visits == 1, "Small pool job did not recover after exception");
        }
        std::vector<std::atomic<int>> visits(257);
        for (auto & count : visits) count = 0;
        pool.run(visits.size(), [&](size_t i) { ++visits[i]; });
        for (const auto & count : visits) require(count == 1, "Pool did not recover after worker exception");
        std::vector<std::thread> submitters;
        for (int i = 0; i < 4; ++i) submitters.emplace_back([&] {
            for (int repeat = 0; repeat < 5; ++repeat) pool.run(visits.size(), [&](size_t row) { ++visits[row]; });
        });
        for (auto & thread : submitters) thread.join();
        for (const auto & count : visits) require(count == 21, "Concurrent pool submissions overlapped incorrectly");
    }
    std::vector<uint8_t> pages(17 * 1024 * 1024 + 13);
    for (size_t i = 0; i < pages.size(); ++i) pages[i] = uint8_t(i * 19 + i / 17);
    const auto original = pages;
    engram_io_pool serial(1), parallel(16);
    const auto checksum = serial.warm(pages.data() + 13, pages.size() - 13);
    require(checksum == parallel.warm(pages.data() + 13, pages.size() - 13), "Warming checksum changed");
    require(pages == original, "Warming modified table bytes");
    require(parallel.warm(nullptr, 0) == 0, "Empty warming failed");
    expect_error([&] { parallel.warm(nullptr, 1); });
    // Model delayed page reads deterministically; timing is diagnostic, while
    // peak overlap verifies the optimization without a flaky speed threshold.
    for (size_t rows : {size_t(24), size_t(72)}) for (auto * pool : {&serial, &parallel}) {
        std::atomic<int> active{0}, peak{0};
        const auto start = std::chrono::steady_clock::now();
        pool->run(rows, [&](size_t) {
            const int current = ++active;
            int previous = peak.load();
            while (previous < current && !peak.compare_exchange_weak(previous, current)) {}
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            --active;
        });
        require(peak <= int(pool->threads()), "Pool exceeded its worker bound");
        if (pool->threads() > 1) require(peak > 1, "Delayed I/O was still serialized");
        std::printf("Simulated blocked reads: rows=%zu threads=%u peak=%d elapsed_ms=%.2f\n", rows, pool->threads(), int(peak),
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    std::puts("I/O pool run/recovery/concurrent-submission/warm/overlap tests passed");
}
