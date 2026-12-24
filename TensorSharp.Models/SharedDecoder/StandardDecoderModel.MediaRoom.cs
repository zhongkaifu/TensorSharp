// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;

using TensorSharp.Runtime.Scheduling;

namespace TensorSharp.Models
{
    /// <summary>
    /// Device room for a request's pictures and recordings, asked for as a lone request's slot asks for its own
    /// (StandardDecoderModel.IdleRoom.cs). The encoders run on the request's thread before the request reaches the scheduler, under the
    /// lock the engine's steps hold, so between two steps: what no running request uses is this thread's to give back, the cheapest
    /// loss first and only as much as the encoder lacks, never the conversation the request itself continues. Where running requests hold
    /// the memory the media wait for one of them to finish, and only media the device has no memory for beside no other request
    /// are refused, with the numbers. Before, an encoder took what it found: with the card full of finished conversations all 38
    /// picture requests sent eight at a time to Gemma 4 26B-A4B on a 24 GB card failed with a bare HTTP 500 in half a second.
    /// </summary>
    public abstract partial class StandardDecoderModel
    {
        /// <summary>What a run leaves ggml-cuda free, or does not start (kCudaRunFloor, ggml_ops_graph_builder.cpp).</summary>
        private const long CudaRunFloorBytes = 128L << 20;

        /// <summary>The least an encoder's next run finds free beyond what its last one, which failed, had.</summary>
        private const long EncoderRoomStepBytes = 512L << 20;

        /// <summary>The media waiting for a running request to finish. A new slot leaves the room the largest of them asks for free
        /// (<see cref="WaitingMediaBytes"/>), so requests admitted meanwhile do not take it first. Changed under the compute lock.</summary>
        private readonly List<MediaRoomRequest> _waitingMedia = new();

        private long _waitingMediaBytes;

        private long WaitingMediaBytes => Volatile.Read(ref _waitingMediaBytes);

        private void NoteWaitingMedia() => Volatile.Write(ref _waitingMediaBytes, _waitingMedia.Count == 0 ? 0 : _waitingMedia.Max(m => m.TargetBytes));

        /// <summary>Requests whose media waited for a running request to finish (tests, diagnostics).</summary>
        internal int MediaWaits { get; private set; }

        /// <summary>Completed when a running request gives up its slot, whatever becomes of that: what media wait on, the lock released.</summary>
        private TaskCompletionSource _slotLeft = new(TaskCreationOptions.RunContinuationsAsynchronously);

        private void NoteSlotLeft()
        {
            if (_verifyRoomWait > 0) _verifyRoomWait--;
            Interlocked.Exchange(ref _slotLeft, new(TaskCreationOptions.RunContinuationsAsynchronously))?.TrySetResult();
        }

        internal override void EnsureRoomForEncoder(MediaRoomRequest request)
        {
            if (!DropsIdleSlotMirrors || DeviceBytes() is not { Total: > 0 } m || m.Free >= SlotHeadroom(m.Total) + request.WeightBytes) return;
            bool mine = HoldComputeLock();
            try
            {
                long headroom = SlotHeadroom(m.Total), weights = request.WeightBytes;
                request.RunFloorBytes = _backend == BackendType.GgmlCuda ? CudaRunFloorBytes : 0;
                GiveBackForMedia(() => DeviceBytes() is { Total: > 0 } now ? Math.Max(0, headroom + weights - now.Free) : 0, request);
                // Weights stay on the device whether or not the run then finds its own memory. Beside running requests they leave what a
                // slot leaves free: placed into the last free bytes (2.2 GB of Gemma 4 26B-A4B's tower, with the first picture after the load),
                // they took what a running request's next step allocates, and its reply ended there.
                long keeps = weights > 0 && _slots is { Count: > 0 } ? headroom : request.RunFloorBytes;
                if (DeviceBytes() is { Total: > 0 } left && left.Free < weights + keeps)
                {
                    static string Mb(long bytes) => (bytes / 1048576.0).ToString("F1", CultureInfo.InvariantCulture);
                    throw new DeviceMemoryExhaustedException($"the device has {Mb(left.Free)} MB free, under " + (weights == 0
                        ? $"the {keeps >> 20} MB a run keeps for ggml-cuda"
                        : $"{Mb(weights)} MB of the encoder's weights and the {keeps >> 20} MB kept free beside them"), null);
                }
            }
            finally { if (mine) Monitor.Exit(GpuComputeLock); }
        }

        internal override void MakeRoomForMedia(MediaRoomRequest request)
        {
            // (Slots across nodes are given back together, not from a request's thread; another executor's memory is its own.)
            if ((!IsGgmlBackend && !DeviceRoomManaged) || SlotApiAcrossNodes)
            {
                base.MakeRoomForMedia(request);
                return;
            }
            bool mine = HoldComputeLock();
            try
            {
                request.RunFloorBytes = _backend == BackendType.GgmlCuda ? CudaRunFloorBytes : 0;
                // The next run is to find more than the last one had: what that was refused, or half as much again.
                var (had, total) = EncoderRoom();
                request.TargetBytes = Math.Max(request.NeededBytes, Math.Max(0, had) + Math.Max(EncoderRoomStepBytes, request.TargetBytes / 2));
                NoteWaitingMedia();
                if (GaveBackForMedia(request)) return;
                if (_slots is not { Count: > 0 } || (total > 0 && request.NeededBytes > total)) throw MediaRefusal(request);
                WaitForARunningRequest(request);
                // Its slot is kept, pooled or gone: room the last run did not find, made free as far as it goes.
                GaveBackForMedia(request);
            }
            finally { if (mine) Monitor.Exit(GpuComputeLock); }
        }

        private DeviceMemoryExhaustedException MediaRefusal(MediaRoomRequest request)
        {
            var (free, total) = DeviceBytes();
            return request.Refusal(Config.Architecture, free, total);
        }

        /// <summary>Takes the compute lock as media preparation holds it (the CLI prepares without it); whether it was taken here.</summary>
        private bool HoldComputeLock()
        {
            if (Monitor.IsEntered(GpuComputeLock)) return false;
            GpuLockWaiters.EnterBetweenSteps(GpuComputeLock);
            return true;
        }

        /// <summary>The free and total bytes of the device the encoders run on, a mesh's first ((-1, -1): not measured).</summary>
        private (long Free, long Total) DeviceBytes()
        {
            if (DeviceRoomManaged) return DeviceMemory(fresh: true) is { Total: > 0 } device ? device : (-1, -1);
            return (_mesh.IsSingleDevice ? DeviceRoomReading() : MeshDeviceMemory(0, 0)) ?? (-1, -1);
        }

        /// <summary>What an encoder's graph can use, the shared arena it grows in place beside the free bytes, and the device's
        /// total.</summary>
        private (long Room, long Total) EncoderRoom()
        {
            var (free, total) = DeviceBytes();
            return free < 0 ? (free, total)
                : (free + (IsGgmlBackend && _mesh.IsSingleDevice && ReferenceEquals(DeviceMemoryProbe, GgmlDeviceMemory) ? StepArenaBytes(0, 0) : 0), total);
        }

        /// <summary>Whether another run of the encoder is worth it: the room it asks for is there, or there is more than it had.</summary>
        private bool GaveBackForMedia(MediaRoomRequest request)
        {
            var (had, _) = EncoderRoom();
            // Direct CUDA's caches live on the device: idle ones are released, as its allocator does inside a step.
            if (DeviceRoomManaged)
                return ReleasesSlotsNow && ReleaseIdleSlots(Math.Max(EncoderRoomStepBytes, request.TargetBytes - Math.Max(0, had)), ContinuedBy(request.CacheScope)) > 0;
            if (had < 0) return false;
            long free = DeviceBytes().Free;
            long deficit = GiveBackForMedia(() => Math.Max(0, request.TargetBytes - EncoderRoom().Room), request);
            // (The arenas given back are room the first run did not have: a graph of a network's own is allocated beside them.)
            return deficit <= 0 || EncoderRoom().Room > had + (1L << 20) || (request.Failures == 1 && DeviceBytes().Free > free + (1L << 20));
        }

        /// <summary>Idle state for <paramref name="request"/>'s media until <paramref name="shortBy"/> is covered
        /// (<see cref="GiveBackIdleDeviceMemory"/>), the conversations' only where theirs lets the encoder in. Those the host has no room
        /// for are released where no other request runs, or where that covers what lacks: short of it the media wait anyway.</summary>
        private long GiveBackForMedia(Func<long> shortBy, MediaRoomRequest request)
        {
            string what = $"{request.RequestId}'s media";
            Func<string, bool> keeps = ContinuedBy(request.CacheScope);
            long deficit = GiveBackIdleDeviceMemory(shortBy, ConversationLoss.None, what, keeps: keeps);
            if (deficit <= 0 || EncoderRoom().Room + KeptDeviceBytes() < request.NeededBytes) return deficit;
            deficit = GiveBackIdleDeviceMemory(shortBy, ConversationLoss.DeviceCopies, what, keeps: keeps);
            return deficit > 0 && KeptDeviceBytes(keeps: keeps) is > 0 and long held && (_slots is not { Count: > 0 } || held >= deficit)
                ? GiveBackIdleDeviceMemory(shortBy, ConversationLoss.Conversations, what, keeps: keeps) : deficit;
        }

        /// <summary>The cached states of the conversation <paramref name="cacheScope"/> names, by payload key (null: none known).</summary>
        private Func<string, bool> ContinuedBy(string cacheScope)
            => cacheScope == null || _prefixCacheSink is not { } cache ? null : key => cache.IsStateOf(key, cacheScope);

        /// <summary>
        /// Waits, the compute lock released, until a running request gave up its slot (finished, failed or was preempted). New slots
        /// leave the room the media ask for free until these are encoded.
        /// </summary>
        private void WaitForARunningRequest(MediaRoomRequest request)
        {
            if (!request.Waited)
            {
                request.Waited = true;
                MediaWaits++;
                _waitingMedia.Add(request);
                NoteWaitingMedia();
                request.Ended = () =>
                {
                    bool mine = HoldComputeLock();
                    try
                    {
                        _waitingMedia.Remove(request);
                        NoteWaitingMedia();
                    }
                    finally { if (mine) Monitor.Exit(GpuComputeLock); }
                };
                Console.Error.WriteLine($"[{Config.Architecture}] no device memory for the encoder of {request.RequestId}'s media beside {_slots.Count} running " +
                    $"request{(_slots.Count == 1 ? "" : "s")}: it waits for one to finish.");
            }
            Task left = Volatile.Read(ref _slotLeft).Task;
            bool waited = RunOutsideGpuComputeLock(() =>
            {
                if (Monitor.IsEntered(GpuComputeLock)) return false;   // held more than once: no step can run, so no request finishes
                // (A request's thread is the thread pool's, which starts another one for a thread blocked in Task.Wait.)
                while (!left.Wait(100, request.Cancellation) && !IsRetiring) { }
                return true;
            });
            if (!waited) throw MediaRefusal(request);
        }
    }
}
