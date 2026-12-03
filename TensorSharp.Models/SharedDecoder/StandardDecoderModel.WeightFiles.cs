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
            GgmlWeightFilesResult result = GgmlWeightFiles.Upload(weights, paths, Math.Clamp(Environment.ProcessorCount, 1, WeightFileReaders),
                HostMappedWeightBytes(), Config.Architecture);
            if (result.Uploaded > 0)
                Console.WriteLine($"  Routed experts resident: {result.Uploaded} stacks, {result.Bytes / (double)(1L << 30):F1} GiB read from " +
                    $"the model files in {watch.Elapsed.TotalSeconds:F1}s{(result.DroppedPageCache ? " (their page cache dropped: the host keeps the mapped tables and experts)" : "")}.");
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
