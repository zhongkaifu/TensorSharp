// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;

using TensorSharp.Graph;

namespace TensorSharp.Cuda
{
    public sealed partial class CudaGraphExecutor
    {
        /// <summary>This executor's boundaries to the next stages' devices, by their allocators (made on first use).</summary>
        private readonly Dictionary<CudaAllocator, CudaStageLink> _stageLinks = new(ReferenceEqualityComparer.Instance);

        /// <summary>Rows go to any CUDA device (another stage's, or this one's) on the devices.</summary>
        public override bool HandsOffTo(IAllocator target) => target is CudaAllocator && Allocator is CudaAllocator;

        /// <summary>
        /// A stage's kept rows on the next stage's CUDA device without the host reading them: a device copy on one device, else
        /// the boundary's <see cref="CudaStageLink"/> (peer to peer, or through its page-locked buffer), ordered on the two
        /// devices' streams. Null (the caller reads the rows back) for rows this executor's device does not hold or while
        /// either device records a step.
        /// </summary>
        public override Tensor HandOff(Tensor rows, IAllocator target, out GraphHandOffPath path)
        {
            path = GraphHandOffPath.None;
            var from = (CudaAllocator)Allocator;
            if (rows?.Storage is not CudaStorage src || target is not CudaAllocator to || !ReferenceEquals(src.AllocatorImpl, from)
                || !rows.IsContiguous() || CudaGraphCapture.IsCapturing(from) || CudaGraphCapture.IsCapturing(to))
                return null;
            long size = rows.ElementType.Size(), bytes = rows.ElementCount() * size;
            var moved = new Tensor(to, rows.ElementType, rows.Sizes);
            try
            {
                var dst = (CudaStorage)moved.Storage;
                if (ReferenceEquals(from, to))
                {
                    dst.CopyDeviceFrom(src, 0, rows.StorageOffset * size, bytes);
                    path = GraphHandOffPath.SameDevice;
                    return moved;
                }
                if (!_stageLinks.TryGetValue(to, out CudaStageLink link)) _stageLinks[to] = link = new CudaStageLink(from, to);
                path = link.Copy(src, rows.StorageOffset * size, dst, 0, bytes);
                return moved;
            }
            catch
            {
                moved.Dispose();
                throw;
            }
        }

        /// <summary>The peer self-test of each boundary of a layer split over <paramref name="stageDevices"/> (stage order; devices
        /// that are not CUDA ones: no boundary), run now with every one of them idle and kept for the process, so no link toggles
        /// peer access at its first hand-off with a stage's work in flight (<see cref="CudaStageLink.ProbeStagePairs"/>).</summary>
        public static void ProbeStageLinks(IReadOnlyList<IAllocator> stageDevices)
        {
            if (stageDevices == null || stageDevices.Count < 2) return;
            var devices = new CudaAllocator[stageDevices.Count];
            for (int i = 0; i < devices.Length; i++) devices[i] = stageDevices[i] as CudaAllocator;
            CudaStageLink.ProbeStagePairs(devices);
        }

        /// <summary>The boundaries' events and page-locked buffers (the executor's Dispose).</summary>
        private void DisposeStageLinks()
        {
            foreach (CudaStageLink link in _stageLinks.Values) link.Dispose();
            _stageLinks.Clear();
        }
    }
}
