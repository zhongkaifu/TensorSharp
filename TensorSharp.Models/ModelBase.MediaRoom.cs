// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Globalization;
using System.Threading;

using TensorSharp.Runtime.Scheduling;

namespace TensorSharp.Models
{
    /// <summary>
    /// The device room one request's pictures and recordings ask for: what its encoders were refused so far
    /// (<see cref="Failed"/>), and the conversation it continues, which making room never releases. One per media preparation
    /// (<see cref="ModelMultimodalInjector"/>), used with the model's compute lock held.
    /// </summary>
    internal sealed class MediaRoomRequest : IDisposable
    {
        internal MediaRoomRequest(string requestId, string cacheScope, CancellationToken cancellation)
            => (RequestId, CacheScope, Cancellation) = (string.IsNullOrEmpty(requestId) ? "the request" : requestId, cacheScope, cancellation);

        public string RequestId { get; }

        /// <summary>The conversation the request continues (<see cref="SequenceState.CacheScope"/>; null: not known).</summary>
        public string CacheScope { get; }

        /// <summary>Ends a wait for other requests' memory.</summary>
        public CancellationToken Cancellation { get; }

        /// <summary>The encoder runs that found no memory.</summary>
        public int Failures { get; private set; }

        /// <summary>The last of them.</summary>
        public Exception Failure { get; private set; }

        /// <summary>The device bytes the refused run needs at the least, as far as known: the allocation the device refused, where a
        /// failure names it, beside <see cref="RunFloorBytes"/>.</summary>
        public long NeededBytes => _askedBytes + RunFloorBytes;

        private long _askedBytes;

        /// <summary>What the backend is left free by a run that starts (set by the model; 0: no such floor).</summary>
        public long RunFloorBytes { get; set; }

        /// <summary>The free device bytes the next run is to find (the model raises it with every failure).</summary>
        public long TargetBytes { get; set; }

        /// <summary>The request waited, or waits, for a running one to finish.</summary>
        public bool Waited { get; set; }

        /// <summary>What the model undoes once the media are encoded, or the request gives up.</summary>
        internal Action Ended { get; set; }

        internal void Failed(Exception failure)
        {
            Failures++;
            Failure = failure;
            for (Exception ex = failure; ex != null; ex = ex.InnerException)
                _askedBytes = Math.Max(_askedBytes, Math.Max(DeviceMemoryFailure.LargestAllocationAsked(ex.Message),
                    (ex as DeviceMemoryExhaustedException)?.NeededBytes ?? 0));
        }

        /// <summary>
        /// The refusal of media no wait would let in: what their encoder needs at the least, and <paramref name="freeBytes"/> of
        /// <paramref name="totalBytes"/> free once everything no running request uses was given back (-1: not known). The hosts answer with
        /// it (<see cref="DeviceMemoryRefusal"/>).
        /// </summary>
        internal DeviceMemoryExhaustedException Refusal(string architecture, long freeBytes, long totalBytes)
        {
            string media = $"{architecture}: the encoder of {RequestId}'s pictures or recordings needs ";
            // A run that failed with that much free needs more than it, whatever the allocation it named.
            string numbers = freeBytes < 0 ? "device memory it could not get"
                : (NeededBytes > freeBytes ? $"at least {Mib(NeededBytes)} MiB of device memory, and the device has {Mib(freeBytes)} MiB free of {Mib(totalBytes)}"
                    : $"more than the {Mib(freeBytes)} MiB of {Mib(totalBytes)} the device has free") + " with everything no running request uses given back";
            return new DeviceMemoryExhaustedException($"{media}{numbers}. Fewer or smaller pictures, or a shorter recording, fit; the request was refused before " +
                "any of it ran.", Failure, null, freeBytes < 0 ? -1 : Math.Max(NeededBytes, freeBytes + 1), freeBytes);

            static string Mib(long bytes) => (Math.Max(0, bytes) >> 20).ToString("N0", CultureInfo.InvariantCulture);
        }

        public void Dispose()
        {
            Action ended = Ended;
            Ended = null;
            ended?.Invoke();
        }
    }

    public abstract partial class ModelBase
    {
        /// <summary>
        /// Before an encoder runs on media no cache holds: a model that keeps finished conversations on the device makes the room an
        /// encoder's smallest run takes from idle state, and throws <see cref="DeviceMemoryExhaustedException"/> where running
        /// requests leave none: the kernels of an encoder run op by op take their scratch where a full device ends the process.
        /// </summary>
        internal virtual void EnsureRoomForEncoder(MediaRoomRequest request) { }

        /// <summary>
        /// An encoder found no device memory for <paramref name="request"/>'s media (<see cref="DeviceMemoryFailure"/>): makes room for
        /// another run and returns, or throws the refusal where nothing is left to give back or to wait for. A model that keeps
        /// no state of finished requests on the device has nothing to give.
        /// </summary>
        internal virtual void MakeRoomForMedia(MediaRoomRequest request) => throw request.Refusal(Config.Architecture, -1, -1);
    }
}
