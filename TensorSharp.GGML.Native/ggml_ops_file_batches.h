// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace tsg
{
    // A model file reopened for reads that go around the page cache (ggml_ops_file_batches.cpp).
    struct BatchFile;
    // `fd`'s file, shared by every caller that names the same one; null where the platform has no such reads.
    std::shared_ptr<BatchFile> batch_file_open(int fd);
    // Whether its reads go around the page cache (false: the file system refused, they are buffered and the pages dropped).
    bool batch_file_direct(const BatchFile& file);

    struct FileRead
    {
        std::shared_ptr<BatchFile> file;
        std::uint64_t at = 0;
        std::size_t bytes = 0;
        std::uint8_t* to = nullptr;
    };

    // Reads run together by the process's pool of readers, oldest batch first, a background one behind every other until
    // somebody waits for it; the caller leaves the destinations alone until the batch has ended. `piece`: the most bytes one
    // reader takes at once (0: the platform's fastest for much to read; small ones let a batch that is needed now in sooner).
    class FileBatch;
    std::shared_ptr<FileBatch> file_batch_start(std::vector<FileRead> reads, bool background = false, std::size_t piece = 0);
    bool file_batch_ended(const FileBatch& batch);
    // Runs what no reader took yet on the calling thread too, and returns once every read ended: false where one failed (the
    // destinations are then undefined).
    bool file_batch_wait(FileBatch& batch);
    // A background batch somebody will wait for soon: read with the others from now on.
    void file_batch_hurry(FileBatch& batch);
    // Nobody wants the batch any more: what no reader took yet is not read. Returns once the destinations are free again.
    void file_batch_cancel(FileBatch& batch);
    // The same without the wait: the destinations are free once file_batch_ended.
    void file_batch_drop(FileBatch& batch);
}
