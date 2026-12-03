// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using TensorSharp.GGML;
using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    public abstract partial class StandardDecoderModel
    {
        /// <summary>Reader threads of the load's file uploads (the legacy DeepSeek loader's measured count).</summary>
        private const int WeightFileReaders = 16;

        private System.Threading.Tasks.Task _expertPrefetch;
        private System.Threading.CancellationTokenSource _expertPrefetchCancel;

        /// <summary>
        /// Start reading the routed experts a discrete GGML device will hold into the page cache while the rest of the load
        /// (the other weights' upload, the caches, the plan) runs: all of them where the host keeps what the load reads (the
        /// page-cache rule keeps it: <see cref="MappedTableWarm.DropsUploadedPageCache"/>), else the first of them in file order
        /// that fit the host allowance beside the host-mapped tables (not read yet: they are warmed after the load), the other
        /// weights and the headroom. <see cref="UploadDeviceExperts"/> stops it when it starts, reads what it reached from memory
        /// and the rest from the disk. The experts' upload is the load's longest part (DeepSeek V4 0731: 86 GiB at the local
        /// disk's ~11 GiB/s on an A40 VM, the legacy's whole load 9.4 s; V4.1 1017: 146 GiB, 11.7 s) and only starts after
        /// the plan.
        /// </summary>
        private void StartExpertPrefetch()
        {
            if (_backend is not (BackendType.GgmlCuda or BackendType.GgmlVulkan) || !_anyMoe || _gguf == null
                || _mesh.TensorParallel > 1 || LayerSplitGroup != null || MoeOffload.IsExplicitlySet)
                return;
            var ranges = new List<(IntPtr Pointer, long Bytes)>();
            long bytes = 0;
            for (int l = 0; l < Config.NumLayers; l++)
                if (_moeLayer[l] && TryGetLayerExperts(l, out var gate, out var up, out var down))
                    foreach (StackedExpertWeights w in new[] { gate, up, down })
                        if (w != null && w.IsExternalView)
                        {
                            ranges.Add((w.Data, w.TotalRawBytes));
                            bytes += w.TotalRawBytes;
                        }
            if (ranges.Count == 0) return;
            if (MappedTableWarm.DropsUploadedPageCache(bytes + NonExpertDeviceBytes(), HostMappedWeightBytes()))
            {
                long budget = MappedTableWarm.HostMemoryAllowance() - MappedTableWarm.Headroom - HostMappedWeightBytes() - NonExpertDeviceBytes();
                int keep = 0;
                for (long taken = 0; keep < ranges.Count && taken + ranges[keep].Bytes <= budget; keep++)
                    taken += ranges[keep].Bytes;
                if (keep == 0) return;
                ranges.RemoveRange(keep, ranges.Count - keep);
            }
            _expertPrefetchCancel = new System.Threading.CancellationTokenSource();
            var cancel = _expertPrefetchCancel.Token;
            GgufFile gguf = _gguf;
            _expertPrefetch = System.Threading.Tasks.Task.Run(() =>
            {
                try { gguf.WarmMappedRanges(ranges, WeightFileReaders, cancel); }
                catch (OperationCanceledException) { }
                catch (System.IO.IOException) { }
            });
        }

        /// <summary>The prefetch stopped (the upload starts, or the load failed).</summary>
        private void StopExpertPrefetch()
        {
            if (_expertPrefetchCancel == null) return;
            _expertPrefetchCancel.Cancel();
            try { _expertPrefetch?.Wait(); }
            catch (AggregateException) { }
            _expertPrefetchCancel.Dispose();
            _expertPrefetchCancel = null;
            _expertPrefetch = null;
        }

        /// <summary>
        /// The routed experts a discrete GGML device keeps whole (every MoE layer the plan leaves on its device, on the
        /// device that runs the layer) made resident at load, read straight from the model files (<see cref="GgmlWeightFiles"/>:
        /// contiguous per-thread file ranges, the mapping never touched, the page cache dropped where the host cannot keep it).
        /// They were bound by the first step that read them, copied out of the mapping one stack after another: DeepSeek V4 0731
        /// on four A40s spent 31.5 s of its warm-up's first decode step on 86 GiB of experts (2.7 GiB/s), and the process kept
        /// those 86 GiB of mapped pages resident for its life (the legacy loader: 90 GiB in 8.9 s, 2.2 GiB resident).
        /// A stack no file holds as it is (a converted copy) is written from its host bytes; a layer on the host, an expert
        /// tier, tensor parallelism and a distributed layer split keep their own residency.
        /// </summary>
        private void UploadDeviceExperts()
        {
            try { UploadDeviceExpertsCore(); }
            finally { StopExpertPrefetch(); }
        }

        private void UploadDeviceExpertsCore()
        {
            // What the prefetch reached is in the page cache; the upload reads the rest (a prefetch still reading would read
            // ranges the upload already passed again, from the disk where it drops their pages).
            StopExpertPrefetch();
            if (_backend is not (BackendType.GgmlCuda or BackendType.GgmlVulkan) || !_anyMoe || _gguf == null || _tierExperts != null
                || _mesh.TensorParallel > 1 || LayerSplitGroup != null)
                return;
            var paths = new List<string>();
            var pathIndex = new Dictionary<string, int>(StringComparer.Ordinal);
            var weights = new List<GgmlWeightFile>();
            for (int l = 0; l < Config.NumLayers; l++)
            {
                if (!_moeLayer[l] || IsExpertLayerOffloaded(l) || !TryGetLayerExperts(l, out var gate, out var up, out var down))
                    continue;
                foreach ((string kind, StackedExpertWeights w) in new[] { ("gate", gate), ("up", up), ("down", down) })
                {
                    if (w == null || w.Data == IntPtr.Zero || w.TotalRawBytes <= 0) continue;
                    int path = -1;
                    long offset = 0;
                    if (w.IsExternalView)
                    {
                        // A view the checkpoint's mappings do not hold (no longer mapped) is left to the first step's binding.
                        if (!_gguf.TryResolveMapped(w.Data, w.TotalRawBytes, out GgufFile file, out offset)) continue;
                        string name = file.FilePaths[0];
                        if (!pathIndex.TryGetValue(name, out path))
                        {
                            pathIndex[name] = path = paths.Count;
                            paths.Add(name);
                        }
                    }
                    weights.Add(new GgmlWeightFile(w.Data, w.Data, w.TotalRawBytes, w.GgmlType, w.PerExpertNe0, w.PerExpertNe1, w.NumExperts,
                        PreloadRankForWeight($"blk.{l}.ffn_{kind}_exps.weight"), path, offset));
                }
            }
            if (weights.Count == 0) return;
            var watch = Stopwatch.StartNew();
            // The rule judges the whole load: the other weights' upload was read through the page cache too.
            GgmlWeightFilesResult result = GgmlWeightFiles.Upload(weights, paths, Math.Clamp(Environment.ProcessorCount, 1, WeightFileReaders),
                HostMappedWeightBytes() + NonExpertDeviceBytes(), Config.Architecture);
            if (result.Uploaded > 0)
                Console.WriteLine($"  Routed experts resident: {result.Uploaded} stacks, {result.Bytes / (double)(1L << 30):F1} GiB read from " +
                    $"the model files in {watch.Elapsed.TotalSeconds:F1}s{(result.DroppedPageCache ? " (their page cache dropped: the host keeps the mapped tables and experts)" : "")}.");
        }

        /// <summary>The routed experts <see cref="UploadDeviceExperts"/> will upload after the plan (every MoE layer not
        /// explicitly on the host, where it runs).</summary>
        private protected override long LaterDeviceUploadBytes()
        {
            if (_backend is not (BackendType.GgmlCuda or BackendType.GgmlVulkan) || !_anyMoe || _mesh == null || _mesh.TensorParallel > 1
                || LayerSplitGroup != null)
                return 0;
            long bytes = 0;
            for (int l = 0; l < Config.NumLayers; l++)
                if (_moeLayer[l] && !MoeOffload.IsLayerOnCpu(l) && TryGetLayerExperts(l, out var gate, out var up, out var down))
                    foreach (StackedExpertWeights w in new[] { gate, up, down })
                        if (w != null && w.IsExternalView) bytes += w.TotalRawBytes;
            return bytes;
        }

        /// <summary>The file-backed weights besides the routed experts and the host-only tables (what the shared loader uploads).</summary>
        private long NonExpertDeviceBytes()
        {
            long bytes = 0;
            foreach (var (name, q) in _quantWeights)
                if (!_stackedExpertMemberNames.Contains(name) && !IsHostOnlyWeight(name) && q.IsFileBacked) bytes += q.RawBytes;
            return bytes;
        }

        /// <summary>What the model reads through its file mappings after the load: the host-only tables and the routed experts
        /// of the layers on the host.</summary>
        private protected override long HostMappedWeightBytes()
        {
            long bytes = 0;
            foreach (var (name, q) in _quantWeights)
                if (IsHostOnlyWeight(name) && q.IsFileBacked) bytes += q.RawBytes;
            for (int l = 0; l < Config.NumLayers; l++)
                if (_moeLayer[l] && IsExpertLayerOffloaded(l) && TryGetLayerExperts(l, out var gate, out var up, out var down))
                    foreach (StackedExpertWeights w in new[] { gate, up, down })
                        if (w != null && w.IsExternalView) bytes += w.TotalRawBytes;
            return bytes;
        }
    }
}
