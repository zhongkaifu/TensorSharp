// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Batches of file reads around the page cache, on one pool of readers.
//
// An expert that neither the device nor page-locked memory holds is read from the model file when a step routes to it
// (ggml_ops_moe_pinned_window.cpp). Read through the page cache, those bytes would take memory twice (the cache's copy
// competes with the page-locked ones in the same cgroup) and evict what else the file's mapping serves. Basalt
// (jesdga95/basalt, MIT, src/core/file_reads.cpp) and Splash (incoai/splash, Apache-2.0, runtime/model/SsdReaders.hpp) read
// theirs the same way: unbuffered, whole experts, many aligned pieces in flight.
//
// An expert's offset and size are multiples of 32 bytes and an unbuffered read wants 4096, so a piece lands in its reader's
// own aligned buffer and is copied from there (1 MiB: the copy stays in the core's cache); a piece that is aligned on both
// sides lands in place. macOS's unbuffered reads (F_NOCACHE) take any offset and destination: every piece lands in place.
#include "ggml_ops_file_batches.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>

#if defined(__linux__) || defined(__APPLE__)
#define TSG_FILE_BATCHES 1
#include <cerrno>
#include <fcntl.h>
#include <sys/param.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace tsg
{
#if defined(TSG_FILE_BATCHES)
    struct BatchFile
    {
        int fd = -1;
        bool direct = false;
        dev_t device{};
        ino_t inode{};
        BatchFile() = default;
        BatchFile(const BatchFile&) = delete;
        BatchFile& operator=(const BatchFile&) = delete;
        ~BatchFile() { if (fd >= 0) close(fd); }
    };

    namespace
    {
        constexpr std::size_t kPage = 4096;
#if defined(__APPLE__)
        // (An M5 Pro's SSD, uncached: 16 readers of 3 MiB pieces 19 GB/s, 12 of 1 MiB 16 to 18.)
        constexpr std::size_t kPiece = std::size_t(4) << 20;
        constexpr bool kAnyAlignment = true;
#else
        constexpr std::size_t kPiece = std::size_t(1) << 20;
        constexpr bool kAnyAlignment = false;
#endif
        constexpr unsigned kReaders = 16;

        // Bytes [at, at + bytes) of `file` to `to`, at most kPiece of them.
        bool read_piece(const BatchFile& file, std::uint64_t at, std::size_t bytes, std::uint8_t* to)
        {
            struct Aligned
            {
                std::uint8_t* data = static_cast<std::uint8_t*>(std::aligned_alloc(kPage, kPiece + 2 * kPage));
                ~Aligned() { std::free(data); }
            };
            const bool pages = file.direct && !kAnyAlignment;
            const std::uint64_t from = pages ? at & ~std::uint64_t(kPage - 1) : at;
            const std::size_t skip = static_cast<std::size_t>(at - from);
            const std::size_t want = pages ? (skip + bytes + kPage - 1) & ~(kPage - 1) : bytes;
            std::uint8_t* into = to;
            if (pages && (skip != 0 || want != bytes || (reinterpret_cast<std::uintptr_t>(to) & (kPage - 1)) != 0))
            {
                static thread_local Aligned s_buffer;
                if (s_buffer.data == nullptr) return false;
                into = s_buffer.data;
            }
            std::size_t done = 0;
            while (done < skip + bytes)   // (the file may end inside the last page)
            {
                const ssize_t got = pread(file.fd, into + done, want - done, static_cast<off_t>(from + done));
                if (got < 0 && errno == EINTR) continue;
                if (got <= 0) return false;
                done += static_cast<std::size_t>(got);
                // An unbuffered read that stopped inside a page can only have met the end of the file.
                if (pages && done % kPage != 0) break;
            }
            if (done < skip + bytes) return false;
            if (into != to) std::memcpy(to, into + skip, bytes);
#if defined(__linux__)
            if (!file.direct) (void)posix_fadvise(file.fd, static_cast<off_t>(at), static_cast<off_t>(bytes), POSIX_FADV_DONTNEED);
#endif
            return true;
        }
    }

    class FileBatch
    {
    public:
        std::vector<FileRead> pieces;
        std::size_t next = 0;              // under the pool's mutex
        std::atomic<std::size_t> ended{ 0 };
        std::atomic<bool> failed{ false };
        bool background = false;
        std::condition_variable done;
    };

    namespace
    {
        class Readers
        {
        public:
            Readers()
            {
                for (unsigned i = 0; i < kReaders; ++i) threads_.emplace_back([this] { loop(); });
            }
            ~Readers()
            {
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    stop_ = true;
                }
                ready_.notify_all();
                for (std::thread& t : threads_) t.join();
            }
            void start(const std::shared_ptr<FileBatch>& batch)
            {
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    (batch->background ? later_ : batches_).push_back(batch);
                }
                ready_.notify_all();
            }
            bool wait(FileBatch& batch)
            {
                std::unique_lock<std::mutex> lock(mutex_);
                promote(batch, /*first=*/true);   // somebody needs it now: the readers take it before anything else
                while (batch.next < batch.pieces.size()) run_one(batch, lock);
                batch.done.wait(lock, [&] { return batch.ended == batch.pieces.size(); });
                return !batch.failed;
            }
            void hurry(FileBatch& batch)
            {
                std::lock_guard<std::mutex> lock(mutex_);
                promote(batch, /*first=*/false);
            }
            void cancel(FileBatch& batch, bool wait)
            {
                std::unique_lock<std::mutex> lock(mutex_);
                if (const std::size_t left = batch.pieces.size() - batch.next; left > 0)
                {
                    batch.failed = true;
                    batch.next += left;
                    batch.ended += left;
                    if (batch.ended == batch.pieces.size()) batch.done.notify_all();
                }
                if (wait) batch.done.wait(lock, [&] { return batch.ended == batch.pieces.size(); });
            }

        private:
            // Moves a background batch to the readers' own queue, in front of it or behind the batches there.
            void promote(FileBatch& batch, bool first)
            {
                if (!batch.background || batch.next >= batch.pieces.size()) return;
                auto it = std::find_if(later_.begin(), later_.end(), [&](const auto& b) { return b.get() == &batch; });
                if (it == later_.end()) return;
                if (first) batches_.push_front(*it);
                else batches_.push_back(*it);
                later_.erase(it);
                batch.background = false;
                ready_.notify_all();
            }
            // Takes the batch's next piece and reads it, the lock released meanwhile.
            void run_one(FileBatch& batch, std::unique_lock<std::mutex>& lock)
            {
                const FileRead& piece = batch.pieces[batch.next++];
                lock.unlock();
                const bool ok = read_piece(*piece.file, piece.at, piece.bytes, piece.to);
                lock.lock();
                if (!ok) batch.failed = true;
                const std::size_t pieces = batch.pieces.size();
                if (++batch.ended == pieces) batch.done.notify_all();
            }
            void loop()
            {
                std::unique_lock<std::mutex> lock(mutex_);
                for (;;)
                {
                    std::shared_ptr<FileBatch> batch;
                    for (auto* queue : { &batches_, &later_ })
                    {
                        while (!queue->empty() && queue->front()->next >= queue->front()->pieces.size()) queue->pop_front();
                        if (!queue->empty()) { batch = queue->front(); break; }
                    }
                    if (batch != nullptr)
                    {
                        run_one(*batch, lock);
                        continue;
                    }
                    if (stop_) return;
                    ready_.wait(lock);
                }
            }

            std::mutex mutex_;
            std::condition_variable ready_;
            std::deque<std::shared_ptr<FileBatch>> batches_, later_;   // later_: the background's, behind every other
            std::vector<std::thread> threads_;
            bool stop_ = false;
        };

        Readers& readers()
        {
            static Readers s_readers;
            return s_readers;
        }
    }

    std::shared_ptr<BatchFile> batch_file_open(int fd)
    {
        static std::mutex s_mutex;
        static std::vector<std::weak_ptr<BatchFile>> s_files;
        struct stat info{};
        if (fd < 0 || fstat(fd, &info) != 0) return nullptr;
        std::lock_guard<std::mutex> lock(s_mutex);
        for (auto it = s_files.begin(); it != s_files.end();)
        {
            const std::shared_ptr<BatchFile> file = it->lock();
            if (file == nullptr) { it = s_files.erase(it); continue; }
            if (file->device == info.st_dev && file->inode == info.st_ino) return file;
            ++it;
        }
        auto file = std::make_shared<BatchFile>();
#if defined(__APPLE__)
        char path[MAXPATHLEN] = {};
        if (fcntl(fd, F_GETPATH, path) != 0) return nullptr;
        file->fd = open(path, O_RDONLY | O_CLOEXEC);
        struct stat opened{};
        // (The path may name another file by now.)
        if (file->fd < 0 || fstat(file->fd, &opened) != 0 || opened.st_dev != info.st_dev || opened.st_ino != info.st_ino) return nullptr;
        file->direct = fcntl(file->fd, F_NOCACHE, 1) == 0;
        (void)fcntl(file->fd, F_RDAHEAD, 0);
#else
        const std::string path = "/proc/self/fd/" + std::to_string(fd);
        file->fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        file->direct = file->fd >= 0;
        // (Some file systems take the flag and refuse the reads.)
        if (std::uint8_t probe[32]; file->direct && info.st_size >= static_cast<off_t>(sizeof(probe)) && !read_piece(*file, 0, sizeof(probe), probe))
        {
            close(file->fd);
            file->fd = -1;
            file->direct = false;
        }
        if (file->fd < 0) file->fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (file->fd < 0) return nullptr;
#endif
        file->device = info.st_dev;
        file->inode = info.st_ino;
        s_files.push_back(file);
        return file;
    }

    bool batch_file_direct(const BatchFile& file) { return file.direct; }

    std::shared_ptr<FileBatch> file_batch_start(std::vector<FileRead> reads, bool background, std::size_t piece)
    {
        piece = piece == 0 ? kPiece : std::min(piece, kPiece);
        auto batch = std::make_shared<FileBatch>();
        batch->background = background;
        for (const FileRead& read : reads)
        {
            // Cut at the file's own multiples of a piece, so that only a read's ends are partial pages.
            for (std::size_t o = 0; o < read.bytes;)
            {
                const std::size_t n = std::min(read.bytes - o, piece - static_cast<std::size_t>((read.at + o) % piece));
                batch->pieces.push_back({ read.file, read.at + o, n, read.to + o });
                o += n;
            }
        }
        if (!batch->pieces.empty()) readers().start(batch);
        return batch;
    }

    bool file_batch_ended(const FileBatch& batch) { return batch.ended.load() == batch.pieces.size(); }

    // (An ended batch does not reach the pool: at process exit the pool goes first, with every batch run.)
    bool file_batch_wait(FileBatch& batch) { return file_batch_ended(batch) ? !batch.failed.load() : readers().wait(batch); }
    void file_batch_hurry(FileBatch& batch) { if (!file_batch_ended(batch)) readers().hurry(batch); }
    void file_batch_cancel(FileBatch& batch) { if (!file_batch_ended(batch)) readers().cancel(batch, /*wait=*/true); }
    void file_batch_drop(FileBatch& batch) { if (!file_batch_ended(batch)) readers().cancel(batch, /*wait=*/false); }
#else
    struct BatchFile {};
    class FileBatch {};
    std::shared_ptr<BatchFile> batch_file_open(int) { return nullptr; }
    bool batch_file_direct(const BatchFile&) { return false; }
    std::shared_ptr<FileBatch> file_batch_start(std::vector<FileRead>, bool, std::size_t) { return std::make_shared<FileBatch>(); }
    bool file_batch_ended(const FileBatch&) { return true; }
    bool file_batch_wait(FileBatch&) { return false; }
    void file_batch_hurry(FileBatch&) {}
    void file_batch_cancel(FileBatch&) {}
    void file_batch_drop(FileBatch&) {}
#endif
}
