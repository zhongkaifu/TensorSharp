// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using TensorSharp.GGML;
using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    /// <summary>
    /// The devices of a load, opened beside the part of it that needs none. A CUDA device's context takes the driver 0.25-0.6 s,
    /// which the load met at its first CUDA call, after about as long spent on file headers, the tokenizer and the page-cache
    /// check. <see cref="OpenAhead"/> starts it on a thread of its own when the load starts; what needs the device sooner waits
    /// in the driver for the same context. The thread then loads the kernels an earlier start used (<see cref="StartupKernels"/>).
    /// </summary>
    public static class LoadDevices
    {
        private static readonly HashSet<int> s_opened = new();

        /// <summary>
        /// Start opening the contexts of the devices a load on <paramref name="backend"/> with <paramref name="placement"/> uses
        /// (null: one device), those this process has not opened yet. Dispose the result when the load is over, whichever way:
        /// it waits for the thread, so that no load ends, and no refused one exits, inside the driver. Never throws: a device
        /// that cannot be opened, or a list that names none, is reported by the load itself.
        /// </summary>
        public static IDisposable OpenAhead(BackendType backend, ModelPlacementOptions placement)
        {
            if (backend != BackendType.GgmlCuda) return Nothing.Instance;
            int[] devices = DevicesToOpen(placement);
            if (devices.Length == 0) return Nothing.Instance;
            return new Opening(Task.Factory.StartNew(() =>
            {
                using (StartupTimeline.Begin("device contexts opened (beside the load)"))
                    GgmlBasicOps.OpenCudaContexts(devices);
                StartupKernels.LoadAhead(devices);
            }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default));
        }

        /// <summary>The devices of <paramref name="placement"/> that no earlier call has been given.</summary>
        internal static int[] DevicesToOpen(ModelPlacementOptions placement)
        {
            int[] devices;
            try
            {
                placement ??= ModelPlacementOptions.Default;
                devices = placement.TpDegree > 1 ? placement.DeviceIds(placement.TpDegree, collectives: true)
                    : placement.LayerSplitDegree > 1 ? placement.DeviceIds(placement.LayerSplitDegree, collectives: false)
                    : new[] { 0 };
            }
            catch (ArgumentException) { return Array.Empty<int>(); }
            lock (s_opened) return devices.Where(s_opened.Add).ToArray();
        }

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
