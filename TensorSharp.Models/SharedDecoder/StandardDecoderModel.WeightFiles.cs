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
        /// weights and the headroom. <see cref="UploadDeviceWeights"/> stops it when it starts, reads what it reached from memory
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
                if (_moeLayer[l])
                    foreach (var (_, w) in LayerExpertStacks(l))
                        if (w.IsExternalView)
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
        /// The file-backed weights (<see cref="ModelBase.DefersWeightFileUpload"/>: the shared preload bound none of them) and the
        /// routed experts a discrete GGML device keeps whole (every MoE layer the plan leaves on its device, on the device that runs
        /// the layer) made resident at load in ONE batch, read straight from the model files (<see cref="GgmlWeightFiles"/>:
        /// contiguous per-thread file ranges in file order, the mapping never touched, the page cache dropped where the host
        /// cannot keep it). The plan ran first, counting the other weights as pending, so the experts' placement does not wait
        /// for their upload: in two batches DeepSeek V4 0731 on four A40s spent 1.3 s on 791 other weights, then 6.2 s on
        /// 86 GiB of experts (the legacy loader: one pass, 90 GiB in 8.9 s).
        /// The experts were bound by the first step that read them, copied out of the mapping one stack after another: 31.5 s
        /// of V4's warm-up's first decode step (2.7 GiB/s), and the process kept those 86 GiB of mapped pages resident for its
        /// life (the legacy: 2.2 GiB resident). A stack no file holds as it is (a converted copy) is written from its host
        /// bytes; a layer on the host, an expert tier and tensor parallelism keep their own residency. A node of a multi-node layer
        /// split uploads the experts of its own layers to its own devices so too (S10b, D91): bound by the first step instead,
        /// GLM-5.3 Flash UD-Q3_K_XL over two nodes of two A40s took 46-80 s of the warm-up's first decode step and kept 65 GB of
        /// the model's mapped pages resident on every node for its life (the legacy's node: 1.9 GB peak).
        /// A layer's stacks under whichever names its family stores them (<see cref="ModelBase.LayerExpertStacks"/>): a
        /// family of fused [gate | up] stacks (Gemma 4, Inkling 2) was passed over, and Gemma 4 26B-A4B's 12 GiB of experts were
        /// bound by the warm-up's first step (2.4 of its 2.9 s on an RTX PRO 4000 host).
        /// </summary>
        private void UploadDeviceWeights()
        {
            try { UploadDeviceWeightsCore(); }
            finally { StopExpertPrefetch(); }
        }

        /// <summary>Tensor parallelism has its own residency (nothing deferred there).</summary>
        private protected override bool DefersWeightFileUpload => _mesh != null && _mesh.TensorParallel == 1;

        /// <summary>Whether a discrete GGML device takes this load's fused projections straight from the parts of the files they
        /// are made of (<see cref="ModelBase.PrepareCudaQuantizedWeightsForInference"/>): their host copies are then made only
        /// for what is left on the host. Tensor parallelism cuts them on the host; a device that shares the host's memory reads
        /// the host copy itself.</summary>
        private bool UploadsFusedWeightsFromTheFiles
            => DefersWeightFileUpload && (_backend == BackendType.GgmlCuda || DiscreteGgmlVulkan);

        private void UploadDeviceWeightsCore()
        {
            // What the prefetch reached is in the page cache; the upload reads the rest (a prefetch still reading would read
            // ranges the upload already passed again, from the disk where it drops their pages).
            StopExpertPrefetch();
            var paths = new List<string>();
            var weights = new List<GgmlWeightFile>();
            CollectDeviceExperts(weights, paths);
            var watch = Stopwatch.StartNew();
            GgmlWeightFilesResult? result = UploadDeferredWeightFiles(weights, paths);
            if (result is { Uploaded: > 0 } experts)
                Console.WriteLine($"  Routed experts resident: {experts.Uploaded} stacks, {experts.Bytes / (double)(1L << 30):F1} GiB, read from " +
                    $"the model files with the other weights in {watch.Elapsed.TotalSeconds:F1}s" +
                    $"{(experts.DroppedPageCache ? " (their page cache dropped: the host keeps the mapped tables and experts)" : "")}.");
        }

        /// <summary>The routed-expert stacks the discrete GGML devices keep whole, each on the device that runs its layer: none
        /// for a layer the plan or <c>--n-cpu-moe</c> leaves on the host, an expert tier (<see cref="_tierExperts"/>: its
        /// slots hold the device's share) or tensor parallelism. A node of a multi-node layer split holds only its own layers'
        /// experts (the others' are not loaded), each on its local stage's device (PreloadRankForWeight).</summary>
        private void CollectDeviceExperts(List<GgmlWeightFile> weights, List<string> paths)
        {
            if (_backend is not (BackendType.GgmlCuda or BackendType.GgmlVulkan) || !_anyMoe || _gguf == null || _tierExperts != null
                || _mesh.TensorParallel > 1)
                return;
            var pathIndex = new Dictionary<string, int>(StringComparer.Ordinal);
            // The trunk's layers and the draft layers after them (a NextN block's experts: left to the first draft step's binding,
            // they were read through the mapping then: GLM-5.3 Flash --spec, 3.8 GiB of model pages in the process for its life).
            for (int l = 0; l < _moeLayer.Length; l++)
            {
                if (!_moeLayer[l] || IsExpertLayerOffloaded(l))
                    continue;
                foreach ((string stackName, StackedExpertWeights w) in LayerExpertStacks(l))
                {
                    if (w.Data == IntPtr.Zero || w.TotalRawBytes <= 0) continue;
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
                        PreloadRankForWeight(stackName), path, offset));
                }
            }
        }

        /// <summary>Tests: the routed-expert stacks' host bytes (the keys their device copies are bound under) of
        /// <paramref name="layer"/>, gate, up and down; empty for a layer without them.</summary>
        internal (IntPtr Data, long Bytes)[] LayerExpertStacksForTests(int layer)
        {
            if (!_moeLayer[layer]) return Array.Empty<(IntPtr, long)>();
            var stacks = new List<(IntPtr, long)>();
            foreach (var (_, w) in LayerExpertStacks(layer))
                if (w.Data != IntPtr.Zero) stacks.Add((w.Data, w.TotalRawBytes));
            return stacks.ToArray();
        }

        /// <summary>Tests (D25): every weight the load kept, by name, with its bytes (a host or device tensor's storage, a quantized
        /// weight's or an expert stack's raw bytes).</summary>
        internal SortedDictionary<string, long> LoadedWeightBytesForTests()
        {
            var bytes = new SortedDictionary<string, long>(StringComparer.Ordinal);
            foreach (var (name, tensor) in _weights) bytes[name] = tensor.Storage.ByteLength;
            foreach (var (name, weight) in _quantWeights) bytes[name] = weight.RawBytes;
            foreach (var (name, stack) in _stackedExpertWeights) bytes[name] = stack.TotalRawBytes;
            return bytes;
        }

        /// <summary>The weights besides the routed experts and the host-only tables that the shared loader uploads from the
        /// files, those fused out of several of their parts included.</summary>
        private long NonExpertDeviceBytes()
        {
            long bytes = 0;
            foreach (var (name, q) in _quantWeights)
                if (!_stackedExpertMemberNames.Contains(name) && !IsHostOnlyWeight(name) && (q.IsFileBacked || q.IsUnfilled)) bytes += q.RawBytes;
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
                if (_moeLayer[l] && IsExpertLayerOffloaded(l))
                    foreach (var (_, w) in LayerExpertStacks(l))
                        if (w.IsExternalView) bytes += w.TotalRawBytes;
            return bytes;
        }
    }
}
