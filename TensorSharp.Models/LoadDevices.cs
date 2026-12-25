// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Threading;
using System.Threading.Tasks;
using TensorSharp.GGML;
using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    /// <summary>
    /// The CUDA device of a load, opened beside the part of it that needs none. A device's context takes the driver 0.15-0.3 s,
    /// which a load met at its first CUDA call, after about as long spent on file headers, the tokenizer and the page-cache
    /// check. <see cref="OpenAhead"/> starts it on a thread of its own when the load starts; what needs the device sooner waits
    /// in the driver for the same context. The thread then loads the kernels an earlier start used (<see cref="StartupKernels"/>).
    /// </summary>
    /// <remarks>Only for a load on one device, the first visible: tensor parallelism and a layer split over several set up
    /// their devices, and the environment NCCL and ggml-cuda read, on the loading thread as before.</remarks>
    public static class LoadDevices
    {
        private static readonly object s_lock = new();
        private static Task s_opening;   // null: not begun

        /// <summary>
        /// Start opening the device a load on <paramref name="backend"/> with <paramref name="placement"/> (null: what the
        /// environment names) uses, once a process. Dispose the result when the load is over, whichever way: it waits for the
        /// thread, one an earlier call started too, so that no load ends, and no refused one exits, inside the driver. Never throws: a device that cannot be opened is reported by the
        /// load itself.
        /// </summary>
        public static IDisposable OpenAhead(BackendType backend, ModelPlacementOptions placement)
        {
            if (backend != BackendType.GgmlCuda || !UsesTheFirstDevice(placement)) return Nothing.Instance;
            lock (s_lock)
            {
                if (s_opening == null)
                {
                    // Here, not there: from now on that thread may be reading the environment.
                    GgmlBasicOps.PrepareCudaEnvironment();
                    s_opening = Task.Factory.StartNew(static () =>
                    {
                        using (StartupTimeline.Begin("device context opened (beside the load)"))
                            GgmlBasicOps.OpenCudaContexts(new[] { 0 });
                        StartupKernels.LoadAhead(0);
                    }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
                }
                return s_opening.IsCompleted ? Nothing.Instance : new Opening(s_opening);
            }
        }

        /// <summary>Whether <paramref name="placement"/> is one device, unnamed: the first visible one.</summary>
        internal static bool UsesTheFirstDevice(ModelPlacementOptions placement)
        {
            try { placement ??= ModelPlacementOptions.FromEnvironment(); }
            catch (ArgumentException) { return false; }   // (the load reports it)
            return placement.TpDegree <= 1 && placement.LayerSplitDegree <= 1 && !placement.NamesDistributedGroup
                && string.IsNullOrEmpty(placement.TpDevices) && string.IsNullOrEmpty(placement.LayerSplitDevices);
        }

        /// <summary>Whether an opening was begun and is over (tests).</summary>
        internal static bool OpeningIsOver { get { lock (s_lock) return s_opening?.IsCompleted == true; } }

        private sealed class Opening(Task task) : IDisposable
        {
            public void Dispose()
            {
                try { task.Wait(); }
                catch (AggregateException) { }
            }
        }

        private sealed class Nothing : IDisposable
        {
            public static readonly Nothing Instance = new();
            public void Dispose() { }
        }
    }
}
