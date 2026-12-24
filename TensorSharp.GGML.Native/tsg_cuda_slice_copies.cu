// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
#include "tsg_cuda_slice_copies.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace tsg
{
    // A stream for each device the thread copied to, and for each slice the event behind its last copy. The events make the
    // waiting thread sleep (cudaEventBlockingSync): in a container the cores it would spin on are the other readers'.
    struct CudaSliceCopies::State
    {
        struct Slice
        {
            int device = -1;           // of its last copy; -1: none under way
            cudaEvent_t event = nullptr;
            int event_device = -1;     // the device whose context the event belongs to
        };
        std::vector<Slice> slices;
        std::vector<cudaStream_t> streams;   // by device
    };

    namespace
    {
        void check(cudaError_t status, const char* what)
        {
            if (status == cudaSuccess) return;
            (void)cudaGetLastError();
            throw std::runtime_error(std::string("copy to the device failed (") + what + "): " + cudaGetErrorString(status));
        }
    }

    CudaSliceCopies::CudaSliceCopies(int slices) : state_(new State)
    {
        state_->slices.resize(static_cast<std::size_t>(slices));
    }

    CudaSliceCopies::~CudaSliceCopies()
    {
        try { finish(); }
        catch (...) {}
        for (State::Slice& s : state_->slices)
            if (s.event != nullptr) (void)cudaEventDestroy(s.event);
        for (cudaStream_t stream : state_->streams)
            if (stream != nullptr) (void)cudaStreamDestroy(stream);
        delete state_;
    }

    bool CudaSliceCopies::start(int slice, void* to, const void* from, std::size_t bytes)
    {
        cudaPointerAttributes where{};
        if (cudaPointerGetAttributes(&where, to) != cudaSuccess || where.type != cudaMemoryTypeDevice || where.device < 0)
        {
            (void)cudaGetLastError();
            return false;
        }
        const int device = where.device;
        State::Slice& s = state_->slices[static_cast<std::size_t>(slice)];
        std::vector<cudaStream_t>& streams = state_->streams;
        if (streams.size() <= static_cast<std::size_t>(device)) streams.resize(static_cast<std::size_t>(device) + 1, nullptr);
        cudaStream_t& stream = streams[static_cast<std::size_t>(device)];
        cudaError_t status = cudaSetDevice(device);
        if (status == cudaSuccess && stream == nullptr) status = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
        if (status == cudaSuccess && s.event != nullptr && s.event_device != device)
        {
            (void)cudaEventDestroy(s.event);
            s.event = nullptr;
        }
        if (status == cudaSuccess && s.event == nullptr)
        {
            status = cudaEventCreateWithFlags(&s.event, cudaEventBlockingSync | cudaEventDisableTiming);
            s.event_device = device;
        }
        if (status != cudaSuccess)
        {
            (void)cudaGetLastError();
            return false;
        }
        // From here on the copy may be under way: what fails now is the upload's failure, not a reason to copy again.
        check(cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, stream), "start");
        s.device = device;
        check(cudaEventRecord(s.event, stream), "event");
        return true;
    }

    void CudaSliceCopies::wait(int slice)
    {
        State::Slice& s = state_->slices[static_cast<std::size_t>(slice)];
        if (s.device < 0) return;
        s.device = -1;
        check(cudaEventSynchronize(s.event), "wait");
    }

    void CudaSliceCopies::finish()
    {
        cudaError_t failed = cudaSuccess;
        for (cudaStream_t stream : state_->streams)
            if (stream != nullptr)
            {
                const cudaError_t status = cudaStreamSynchronize(stream);
                if (failed == cudaSuccess) failed = status;
            }
        for (State::Slice& s : state_->slices) s.device = -1;
        check(failed, "finish");
    }
}
