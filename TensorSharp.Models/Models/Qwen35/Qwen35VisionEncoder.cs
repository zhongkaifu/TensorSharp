// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Numerics;
using System.Numerics.Tensors;
using System.Threading.Tasks;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.MLX;

namespace TensorSharp.Models
{
    public partial class Qwen35VisionEncoder : IDisposable
    {
        private readonly Dictionary<string, Tensor> _weights = new();
        private readonly Dictionary<string, Tensor> _transposedWeights = new();
        private readonly Dictionary<long, Tensor> _positionEmbeddingCache = new();
        private readonly Dictionary<long, RopeCache> _ropeCache = new();
        private readonly Dictionary<long, int[]> _blockOrderCache = new();
        // Device-resident RoPE tables (direct-CUDA path only), keyed by geometry.
        private readonly Dictionary<long, (Tensor Cos, Tensor Sin)> _ropeDeviceCache = new();
        private readonly IAllocator _allocator;
        private readonly bool _useNativeAttention;
        private readonly bool _qwenImage21;
        // Qwen4Exp's transformer MLPs use tanh GELU, but its final patch merger
        // uses GELU(erf). Keep that contract separate from the block activation.
        private readonly bool _mergerGeluErf;
        // Pure-C# CPU backend (CpuAllocator): load-time dequant stays managed and the linear
        // layers run on the packed SGEMM against weights packed once (see CpuLinear).
        private readonly bool _cpuManaged;
        // Direct-CUDA backend. Tensor data lives in device memory and every raw
        // host pointer checkout (TensorComputePrimitives.GetFloatPointer) forces a
        // synchronous DtoH copy plus a re-upload on the next kernel, so the encoder
        // must stay on tensor ops end to end. See CudaSelfAttention.
        private readonly bool _cudaDirect;
        // Optional ModelBase reference for cooperative GpuComputeLock
        // yielding between encoder blocks. See Gemma4VisionEncoder.
        private ModelBase _hostModel;
        private Qwen4ExpRuntimeModel _coldCudaTowerOwner;
        private readonly object _residencyLock = new();
        private int _mediaPreparations;
        private bool _madeRoomForMedia;

        public void SetHostModel(ModelBase model)
        {
            _hostModel = model;
            _coldCudaTowerOwner = model is Qwen4ExpRuntimeModel { DFlashSettings.MixerInputTaps: true } qwen4
                && qwen4.Mesh.IsSingleDevice && _allocator is GgmlAllocator { Context.BackendType: GgmlBackendType.Cuda }
                && GgmlBasicOps.TryGetDeviceMemoryInfo(out _, out long total)
                && total is > 0 and <= (24L << 30) ? qwen4 : null;
        }

        /// <summary>Tests: stands in for the host model's <see cref="ModelBase.ServesExpertsFromHost"/>.</summary>
        internal bool? ServesExpertsFromHostForTests { get; set; }

        /// <summary>The language model beside the tower runs past its device's memory (it serves routed experts from the
        /// host), so the tower's device copies come out of the memory those experts are read through.</summary>
        private bool HostModelServesExpertsFromHost => ServesExpertsFromHostForTests ?? _hostModel?.ServesExpertsFromHost ?? false;

        private bool ReleasesIdleDeviceCopies => HostModelServesExpertsFromHost || _coldCudaTowerOwner != null;

        /// <summary>
        /// Drops the device copies the GGML ops keep of the tower's host tensors (its weights, their F16 and transposed
        /// copies, the position and rotary tables); the next encode binds them again. Returns how many tensors it released
        /// (a tensor no op bound costs a lookup). The weights' host bytes stay.
        /// </summary>
        public int ReleaseDeviceCopies()
        {
            int released = 0;
            void Release(Tensor t)
            {
                if (t == null) return;
                DeviceResidency.InvalidateHostCopy(_allocator, TensorComputePrimitives.GetStoragePointer(t));
                released++;
            }
            foreach (Tensor t in _weights.Values) Release(t);
            foreach (Tensor t in _f16Linears.Values) Release(t);
            foreach (Tensor t in _transposedWeights.Values) Release(t);
            foreach (Tensor t in _positionEmbeddingCache.Values) Release(t);
            foreach (var (cos, sin) in _ropeDeviceCache.Values)
            {
                Release(cos);
                Release(sin);
            }
            return released;
        }

        /// <summary>
        /// After a request's media are encoded: beside a language model that serves experts from the host, drop the tower's
        /// device copies (<see cref="ReleaseDeviceCopies"/>), so an image request does not leave them resident for the
        /// answers that follow (see <see cref="WarmUp"/>); the next image uploads them again. Elsewhere they stay.
        /// </summary>
        public void ReleaseDeviceCopiesWhenHostServesExperts()
        {
            lock (_residencyLock)
                if (_mediaPreparations == 0 && HostModelServesExpertsFromHost)
                    ReleaseDeviceCopies();
        }

        // Preparations can interleave when an encode yields the GPU lock. Keep the mirrors until the last one finishes.
        internal void BeginMediaPreparation()
        {
            lock (_residencyLock)
                _mediaPreparations++;
        }

        internal void MakeRoomForUncachedMedia()
        {
            Qwen4ExpRuntimeModel owner = _coldCudaTowerOwner;
            if (owner == null) return;
            lock (owner.GpuComputeLock)
            lock (_residencyLock)
            {
                if (_madeRoomForMedia) return;
                owner.ReclaimCudaGraphMemoryForVision();
                _madeRoomForMedia = true;
            }
        }

        internal void EndMediaPreparation()
        {
            lock (_residencyLock)
            {
                if (--_mediaPreparations != 0) return;
                _madeRoomForMedia = false;
                if (ReleasesIdleDeviceCopies)
                    ReleaseDeviceCopies();
            }
        }

        /// <summary>
        /// Encode one small blank frame (a frame pair on a video-capable tower) so the first real request does not pay the
        /// tower's one-time device setup: on a CUDA server beside its language model, the first clip's encoder graphs took
        /// about 10 s more than the next clip's, and an image encoded first left 0.6 s of that. GGML GPU backends only;
        /// TS_QWEN_VISION_WARMUP=0 skips it. Towers that release their idle device copies also skip warm-up. The copies
        /// outlived warm-up, and Qwen3.8
        /// Flash Next on a 48 GB M5 Pro (tiered experts read from the host) then had 1.4 GB less to page its experts
        /// through: after a 4K-token prompt and a long answer, four concurrent requests decoded 49 tok/s in all where a
        /// fresh server decoded 69 (63 and 63 without the warm-up). An idle projector also left too little memory for text
        /// prefill after mixed-length DFlash2 requests on a 24 GiB CUDA device.
        /// </summary>
        public void WarmUp()
        {
            if (!_useNativeAttention || Environment.GetEnvironmentVariable("TS_QWEN_VISION_WARMUP") == "0"
                || _allocator is not GgmlAllocator ggml || ggml.Context.BackendType == GgmlBackendType.Cpu
                || ReleasesIdleDeviceCopies)
                return;
            int side = 4 * _patchSize * _spatialMergeSize;
            var frame = new float[3 * side * side];
            using Tensor warm = TemporalPatchSize == 2 ? Encode(frame, frame, side, side) : Encode(frame, side, side);
        }

        private readonly int _imageSize;
        private readonly int _patchSize;
        private readonly int _hiddenSize;
        private readonly int _intermediateSize;
        private readonly int _numHeads;
        private readonly int _blockCount;
        private readonly float _eps;
        private readonly int _projectionDim;
        private readonly int _spatialMergeSize;
        private readonly int _gridPerSide;
        private readonly float _ropeTheta;
        private readonly string[] _blockPrefixes;

        private sealed class RopeCache
        {
            public required float[] CosTable { get; init; }
            public required float[] SinTable { get; init; }
            /// <summary>The same rotation as ggml vision-rope positions: (row, column, row, column) blocks of one entry per
            /// patch, in block order.</summary>
            public required int[] Positions { get; init; }
        }

        public int ProjectionDim => _projectionDim;
        public int PatchSize => _patchSize;
        public int SpatialMergeSize => _spatialMergeSize;

        /// <summary>
        /// Frames the patch embedding merges into one temporal patch: 2 when the
        /// projector ships the second conv slice (<c>v.patch_embd.weight.1</c>), as
        /// every Qwen-VL tower does, else 1. A still image fills both slices with
        /// itself (the combined weight); a video pair fills them with consecutive
        /// frames through <see cref="Encode(float[], float[], int, int)"/>.
        /// </summary>
        public int TemporalPatchSize => _weights.ContainsKey("v.patch_embd.weight.1") ? 2 : 1;

        /// <summary>The tower blocks a DeepStack merger also projects (Qwen3-VL's <c>v.deepstack.N</c>), ascending; empty
        /// for a tower without them (Qwen 3.5).</summary>
        private int[] _deepStackBlocks = Array.Empty<int>();

        /// <summary>DeepStack mergers in the projector (0 for Qwen 3.5's tower, 3 for Qwen3-VL's).</summary>
        public int DeepStackCount => _deepStackBlocks.Length;

        /// <summary>
        /// When set, <see cref="Encode(float[], int, int)"/> and the video-pair overload return
        /// [tokens, ProjectionDim * (1 + DeepStackCount)]: each row the final merger's values, then each DeepStack
        /// merger's in block order (the layout llama.cpp's qwen3vl_merger projector produces). A model whose layers take
        /// the taps (Qwen3-VL) sets it; off, the encoder returns the final merger's rows only.
        /// </summary>
        public bool ConcatenateDeepStack { get; set; }

        public Qwen35VisionEncoder(string mmProjPath, IAllocator allocator, bool qwenImage21 = false,
            bool mergerGeluErf = false)
        {
            _qwenImage21 = qwenImage21;
            _mergerGeluErf = mergerGeluErf;
            _allocator = allocator;
            _useNativeAttention = allocator is GgmlAllocator;
            _cudaDirect = allocator is TensorSharp.Cuda.CudaAllocator;
            _cpuManaged = allocator is TensorSharp.Cpu.CpuAllocator;
            using var gguf = new GgufFile(mmProjPath);
            if (qwenImage21) QwenImage.QwenImage21CompanionValidation.ValidateVision(gguf);

            _imageSize = (int)gguf.GetUint32("clip.vision.image_size", 768);
            _patchSize = (int)gguf.GetUint32("clip.vision.patch_size", 16);
            _hiddenSize = (int)gguf.GetUint32("clip.vision.embedding_length", 1152);
            _intermediateSize = (int)gguf.GetUint32("clip.vision.feed_forward_length", 4304);
            _numHeads = (int)gguf.GetUint32("clip.vision.attention.head_count", 16);
            _blockCount = (int)gguf.GetUint32("clip.vision.block_count", 27);
            _eps = gguf.GetFloat32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
            _projectionDim = (int)gguf.GetUint32("clip.vision.projection_dim", 4096);
            _spatialMergeSize = (int)gguf.GetUint32("clip.vision.spatial_merge_size", 2);
            _ropeTheta = gguf.GetFloat32("clip.vision.rope.freq_base", 10000f);
            _gridPerSide = _imageSize / _patchSize;

            Console.WriteLine($"Qwen3.5 Vision encoder: imageSize={_imageSize}, patchSize={_patchSize}, " +
                $"hidden={_hiddenSize}, intermediate={_intermediateSize}, heads={_numHeads}, " +
                $"blocks={_blockCount}, projDim={_projectionDim}, mergeSize={_spatialMergeSize}, " +
                $"gridPerSide={_gridPerSide}, ropeTheta={_ropeTheta}");

            _blockPrefixes = new string[_blockCount];
            for (int i = 0; i < _blockCount; i++)
                _blockPrefixes[i] = $"v.blk.{i}";

            LoadWeights(gguf);
            CombineTemporalPatchWeights();
            var deepStack = new List<int>();
            for (int i = 0; i < _blockCount; i++)
                if (_weights.ContainsKey($"v.deepstack.{i}.norm.weight")) deepStack.Add(i);
            _deepStackBlocks = deepStack.ToArray();
        }

        private void LoadWeights(GgufFile gguf)
        {
            Console.Write("Loading vision encoder weights...");
            int count = 0;
            foreach (var kv in gguf.Tensors)
            {
                var info = kv.Value;
                byte[] raw = gguf.ReadTensorData(info);

                long numElements = info.NumElements;
                float[] f32 = new float[numElements];

                if (info.Type == GgmlTensorType.F32)
                    Buffer.BlockCopy(raw, 0, f32, 0, raw.Length);
                else if (_cpuManaged)
                    // The pure-C# backend never calls native dequant, whichever model
                    // (if any) last set NativeDequant.PreferManaged.
                    ManagedQuantizedOps.DequantizeToFloat32((int)info.Type, raw, 0, f32, 0, numElements);
                else
                    NativeDequant.DequantizeToFloat32((int)info.Type, raw, 0, f32, 0, numElements);

                long[] ggufShape = new long[info.Shape.Length];
                for (int i = 0; i < info.Shape.Length; i++)
                    ggufShape[i] = (long)info.Shape[i];

                long[] tsShape = new long[ggufShape.Length];
                for (int i = 0; i < ggufShape.Length; i++)
                    tsShape[i] = ggufShape[ggufShape.Length - 1 - i];

                var tensor = new Tensor(_allocator, DType.Float32, tsShape);
                tensor.SetElementsAsFloat(f32);
                _weights[info.Name] = tensor;
                count++;
            }
            Console.WriteLine($" done ({count} tensors)");
        }

        private unsafe void CombineTemporalPatchWeights()
        {
            if (!_weights.ContainsKey("v.patch_embd.weight") ||
                !_weights.ContainsKey("v.patch_embd.weight.1"))
                return;

            var w0 = _weights["v.patch_embd.weight"];
            var w1 = _weights["v.patch_embd.weight.1"];
            var combined = new Tensor(_allocator, DType.Float32, w0.Sizes);
            Ops.Add(combined, w0, w1);
            _weights["v.patch_embd.combined"] = combined;
        }

        /// <summary>
        /// Encode an image into vision embeddings ready to be injected into the text model.
        /// Input: pixelValues float array in channel-first [C, H, W], resized dimensions.
        /// Output: Tensor of shape [numMergedTokens, projectionDim].
        /// </summary>
        public Tensor Encode(float[] pixelValues, int resizedH, int resizedW)
            => ConcatenateDeepStack && DeepStackCount > 0
                ? EncodeConcatenated(pixelValues, null, resizedH, resizedW)
                : EncodeCore(pixelValues, null, resizedH, resizedW);

        /// <summary>The final merger's rows with every DeepStack merger's beside them (<see cref="ConcatenateDeepStack"/>).</summary>
        private Tensor EncodeConcatenated(float[] pixelValues, float[] secondFrame, int resizedH, int resizedW)
        {
            var taps = new List<Tensor>();
            Tensor main = null;
            try
            {
                main = EncodeCore(pixelValues, secondFrame, resizedH, resizedW, taps, tapsInGraph: true);
                if (taps.Count == 0 && main.Sizes[1] == (long)_projectionDim * (1 + DeepStackCount))
                {
                    // The merged graph ran the DeepStack mergers itself: its rows are already [main | tap 0 | ...].
                    Tensor fused = main;
                    main = null;
                    return fused;
                }
                if (taps.Count != DeepStackCount)
                    throw new InvalidOperationException($"The tower produced {taps.Count} DeepStack taps; its projector has {DeepStackCount}.");
                long tokens = main.Sizes[0], width = main.Sizes[1];
                var result = new Tensor(_allocator, DType.Float32, tokens, width * (1 + taps.Count));
                try
                {
                    CopyColumns(result, 0, main);
                    for (int i = 0; i < taps.Count; i++)
                        CopyColumns(result, width * (1 + i), taps[i]);
                }
                catch
                {
                    result.Dispose();
                    throw;
                }
                return result;
            }
            finally
            {
                main?.Dispose();
                foreach (Tensor tap in taps) tap.Dispose();
            }
        }

        private static void CopyColumns(Tensor destination, long column, Tensor source)
        {
            using Tensor columns = destination.Narrow(1, column, source.Sizes[1]);
            Ops.Copy(columns, source);
        }

        /// <summary>
        /// Encode one temporal patch of a video: two consecutive sampled frames, both
        /// channel-first [C, H, W] at the same resized size, merged by the patch
        /// embedding's two temporal conv slices exactly as the Qwen-VL processor stacks
        /// them (frame order matters: the first frame meets <c>v.patch_embd.weight</c>,
        /// the second <c>v.patch_embd.weight.1</c>). Everything after the patch
        /// embedding is the still-image path, which is the reference behaviour: the
        /// tower attends within one temporal patch only. Output:
        /// [numMergedTokens, projectionDim], the same token count as one still frame.
        /// </summary>
        public Tensor Encode(float[] firstFrame, float[] secondFrame, int resizedH, int resizedW)
        {
            ArgumentNullException.ThrowIfNull(firstFrame);
            ArgumentNullException.ThrowIfNull(secondFrame);
            if (TemporalPatchSize != 2)
                throw new NotSupportedException(
                    "This vision projector has no second temporal patch slice (v.patch_embd.weight.1), " +
                    "so it cannot merge a pair of video frames.");
            if (firstFrame.Length != secondFrame.Length)
                throw new ArgumentException("Both frames of a temporal patch must have the same resized size.");
            return ConcatenateDeepStack && DeepStackCount > 0
                ? EncodeConcatenated(firstFrame, secondFrame, resizedH, resizedW)
                : EncodeCore(firstFrame, secondFrame, resizedH, resizedW);
        }

        // Patches the merged graph stacks per call when it encodes several video pairs (TS_QWEN_VISION_BATCH_PATCHES; 0 or
        // anything below two pairs encodes one pair per graph). Stacking pays where pairs are small: 32 pairs of 448 patches
        // took 1,061 ms one per graph and 902-953 ms at 4,096-24,576 patches per graph on CUDA, while pairs of 2,880 patches
        // already fill the GPU (178 ms a pair either way). The default keeps the activations near half a gigabyte.
        private static readonly int s_videoBatchPatches =
            int.TryParse(Environment.GetEnvironmentVariable("TS_QWEN_VISION_BATCH_PATCHES"), out int batchPatches) && batchPatches >= 0
                ? batchPatches : 8192;

        /// <summary>
        /// Encode the temporal patches of one clip: pair <c>i</c> is (<paramref name="firstFrames"/>[i],
        /// <paramref name="secondFrames"/>[i]), every frame channel-first [C, H, W] at the same resized size. Returns one
        /// tensor per pair, each what <see cref="Encode(float[], float[], int, int)"/> returns for that pair. On the GGML
        /// backends the merged graph stacks several pairs per call (the linears and norms see every row at once, attention
        /// stays within a pair), which a clip of dozens of pairs is otherwise dominated by; elsewhere, or when the backend
        /// declines, the pairs are encoded one at a time.
        /// </summary>
        public Tensor[] EncodeVideoPairs(IReadOnlyList<float[]> firstFrames, IReadOnlyList<float[]> secondFrames, int resizedH, int resizedW)
        {
            ArgumentNullException.ThrowIfNull(firstFrames);
            ArgumentNullException.ThrowIfNull(secondFrames);
            if (firstFrames.Count != secondFrames.Count)
                throw new ArgumentException("Every temporal patch needs a first and a second frame.");
            int count = firstFrames.Count;
            var results = new Tensor[count];
            try
            {
                int patches = checked((resizedH / _patchSize) * (resizedW / _patchSize));
                int perCall = patches > 0 ? s_videoBatchPatches / patches : 0;
                for (int i = 0; i < count;)
                {
                    int take = Math.Min(perCall, count - i);
                    if (take > 1 && TemporalPatchSize == 2 && _useNativeAttention && !s_traceEnabled && !s_ropeTables
                        && !_batchedEncoderFailed && TryEncodePairBatch(firstFrames, secondFrames, i, take, resizedH, resizedW, results))
                    {
                        i += take;
                        continue;
                    }
                    results[i] = Encode(firstFrames[i], secondFrames[i], resizedH, resizedW);
                    i++;
                }
                return results;
            }
            catch
            {
                foreach (Tensor t in results) t?.Dispose();
                throw;
            }
        }

        private bool TryEncodePairBatch(IReadOnlyList<float[]> firstFrames, IReadOnlyList<float[]> secondFrames,
            int start, int count, int resizedH, int resizedW, Tensor[] results)
        {
            int factor = checked(_patchSize * _spatialMergeSize);
            if (resizedH <= 0 || resizedW <= 0 || resizedH % factor != 0 || resizedW % factor != 0)
                throw new ArgumentException($"Vision dimensions must be positive multiples of {factor}.");
            long expectedPixels = checked(3L * resizedH * resizedW);
            for (int k = start; k < start + count; k++)
                if (firstFrames[k]?.LongLength != expectedPixels || secondFrames[k]?.LongLength != expectedPixels)
                    throw new ArgumentException("Each frame must contain exactly 3 * height * width channel-first values.");

            long encodeStart = Stopwatch.GetTimestamp();
            int gridH = resizedH / _patchSize, gridW = resizedW / _patchSize;
            int numPatches = gridH * gridW;
            int headDim = _hiddenSize / _numHeads;
            int halfDim = headDim / 2;
            int unit = _spatialMergeSize * _spatialMergeSize;
            RopeCache rope = GetOrCreateRopeCache(gridH, gridW, numPatches, halfDim);
            bool withTaps = ConcatenateDeepStack && DeepStackCount > 0;

            var stacked = new Tensor(_allocator, DType.Float32, (long)count * numPatches, _hiddenSize);
            Tensor projected = null;
            try
            {
                for (int k = 0; k < count; k++)
                {
                    using Tensor embedded = PatchEmbed(firstFrames[start + k], secondFrames[start + k], resizedH, resizedW, gridH, gridW);
                    AddPositionEmbedding(embedded, gridH, gridW);
                    using Tensor rows = stacked.Narrow(0, (long)k * numPatches, numPatches);
                    Ops.Copy(rows, embedded);
                }
                long blocksStart = Stopwatch.GetTimestamp();
                projected = TryWholeEncoderMerged(stacked, numPatches, headDim, halfDim, rope, withTaps, count);
                if (projected == null)
                    return false;
                long tokens = numPatches / unit;
                for (int k = 0; k < count; k++)
                {
                    using Tensor part = projected.Narrow(0, k * tokens, tokens);
                    results[start + k] = Ops.NewContiguous(part);
                }
                double tickMs = 1000.0 / Stopwatch.Frequency;
                Console.WriteLine($"  Vision encode: {(Stopwatch.GetTimestamp() - encodeStart) * tickMs:F0} ms total for {count} video pairs " +
                    $"(patchEmbed {(blocksStart - encodeStart) * tickMs:F0} ms, blocks+merger " +
                    $"{(Stopwatch.GetTimestamp() - blocksStart) * tickMs:F0} ms), {numPatches} patches -> {tokens} tokens each");
                return true;
            }
            finally
            {
                stacked.Dispose();
                projected?.Dispose();
            }
        }

        /// <param name="tapsInGraph">With <paramref name="deepStack"/>: try the merged graph that also runs the DeepStack mergers
        /// first; when it runs, the result is already [tokens, out * (1 + taps)] and <paramref name="deepStack"/> stays empty.</param>
        private unsafe Tensor EncodeCore(float[] pixelValues, float[] secondFrame, int resizedH, int resizedW, List<Tensor> deepStack = null,
            bool tapsInGraph = false)
        {
            ArgumentNullException.ThrowIfNull(pixelValues);
            int factor = checked(_patchSize * _spatialMergeSize);
            if (resizedH <= 0 || resizedW <= 0 || resizedH % factor != 0 || resizedW % factor != 0)
                throw new ArgumentException($"Vision dimensions must be positive multiples of {factor}.");
            long expectedPixels = checked(3L * resizedH * resizedW);
            if (pixelValues.LongLength != expectedPixels ||
                (secondFrame != null && secondFrame.LongLength != expectedPixels))
                throw new ArgumentException("Each frame must contain exactly 3 * height * width channel-first values.");
            long encodeStart = Stopwatch.GetTimestamp();
            int gridH = resizedH / _patchSize;
            int gridW = resizedW / _patchSize;
            int numPatches = gridH * gridW;
            int headDim = _hiddenSize / _numHeads;
            int halfDim = headDim / 2;


            // 1. Patch embedding (Conv2D). The im2col rows are emitted directly in
            //    spatial-merge block order, so the separate raster->block reorder
            //    pass (a full [numPatches, hiddenSize] copy, and on a device
            //    allocator a full round trip) is not needed. The position
            //    embedding below is built in the same order, so the sum is exactly
            //    the raster pipeline's result with its rows permuted.
            long t0 = Stopwatch.GetTimestamp();
            var blockOrdered = PatchEmbed(pixelValues, secondFrame, resizedH, resizedW, gridH, gridW);
            long patchEmbedTicks = Stopwatch.GetTimestamp() - t0;
            Trace("patchEmbed", blockOrdered);

            // 2. Position embedding (bilinear interpolation, block order)
            AddPositionEmbedding(blockOrdered, gridH, gridW);
            Trace("blockOrder", blockOrdered);

            // 3. Build block-order grid coordinate arrays for RoPE
            RopeCache ropeCache = GetOrCreateRopeCache(gridH, gridW, numPatches, halfDim);

            // 4. Encoder blocks
            long blocksStart = Stopwatch.GetTimestamp();
            // Fast path: run ALL blocks as one device-resident GGML graph (one
            // sync, residual kept on-device) instead of 2 synchronous PCIe
            // round-tripping dispatches per block. Falls back to the per-block
            // loop on any failure. CPU-allocator path keeps the per-block loop.
            bool wholeEncoderDone = false;
            if ((deepStack == null || tapsInGraph) && _useNativeAttention && !s_traceEnabled)
            {
                Tensor mergedProjection = TryWholeEncoderMerged(blockOrdered, numPatches, headDim, halfDim,
                    ropeCache, withTaps: deepStack != null);
                if (mergedProjection != null)
                {
                    blockOrdered.Dispose();
                    double tickMs = 1000.0 / Stopwatch.Frequency;
                    Console.WriteLine($"  Vision encode: {(Stopwatch.GetTimestamp() - encodeStart) * tickMs:F0} ms total " +
                        $"(patchEmbed {patchEmbedTicks * tickMs:F0} ms, blocks+merger " +
                        $"{(Stopwatch.GetTimestamp() - blocksStart) * tickMs:F0} ms), " +
                        $"{numPatches} patches -> {mergedProjection.Sizes[0]} tokens");
                    DumpProjection(mergedProjection);
                    return mergedProjection;
                }
            }
            if (deepStack == null && _useNativeAttention)
            {
                wholeEncoderDone = TryWholeEncoderFused(blockOrdered, numPatches, headDim, halfDim,
                    ropeCache.CosTable, ropeCache.SinTable);
            }
            if (!wholeEncoderDone)
            {
                // Deepstack needs the residual at three tap boundaries, not a host
                // round trip for every transformer block: the Qwen-Image tower on
                // CUDA, and any tower whose taps are wanted on a GGML backend (the
                // Qwen3-VL chat models), fuse each range through its tap and project
                // before starting the next. The blocks keep their own GELU
                // (TryWholeEncoderFused's geluErf: erf only on the Qwen-Image tower).
                bool fuseRanges = UseFusedVision21 || (deepStack != null && _useNativeAttention);
                for (int i = 0; i < _blockCount; i++)
                {
                    if (!s_traceEnabled && !fuseRanges)
                        Console.Write($"\r  Vision encoder block {i + 1}/{_blockCount}...");
                    bool rangeDone = false;
                    if (fuseRanges && !s_traceEnabled)
                    {
                        int end = i;
                        while (end + 1 < _blockCount &&
                            (deepStack == null || !_weights.ContainsKey($"v.deepstack.{end}.norm.weight"))) end++;
                        rangeDone = TryWholeEncoderFused(blockOrdered, numPatches, headDim, halfDim,
                            ropeCache.CosTable, ropeCache.SinTable, i, end - i + 1);
                        if (rangeDone) i = end;
                    }
                    if (!rangeDone)
                        blockOrdered = EncoderBlock(blockOrdered, i, numPatches, headDim, halfDim,
                            ropeCache.CosTable, ropeCache.SinTable);
                    if (deepStack != null && _weights.ContainsKey($"v.deepstack.{i}.norm.weight"))
                        deepStack.Add(ProjectDeepStack(blockOrdered, i, numPatches));
                    Trace($"block{i}", blockOrdered);
                    // Flush MLX's lazy graph at every block boundary. Without this
                    // the [numHeads, numPatches, numPatches] attention-scores
                    // intermediate (~340 MB at 768x768, multiple GB for larger
                    // images) from every previous block stays referenced as a
                    // graph input until the next forced host read in
                    // VisionSelfAttention. Evaluating them all together exceeds
                    // the Metal command-buffer budget and crashes with
                    // kIOGPUCommandBufferCallbackErrorOutOfMemory. AsyncEval kicks
                    // the GPU so block N's intermediates are freed while the host
                    // queues block N+1.
                    MlxFusedOps.TryAsyncEvaluate(blockOrdered);
                    // Yield GpuComputeLock between encoder blocks so concurrent
                    // decode requests on the engine worker stay responsive.
                    _hostModel?.YieldGpuComputeLock();
                }
            }
            // Drain before splitting the phase timings; direct-CUDA kernels are
            // queued, not awaited, so an unsynchronized "blocks" number would just
            // measure launch overhead.
            if (_cudaDirect && _allocator is TensorSharp.Cuda.CudaAllocator blocksAllocator)
                blocksAllocator.Synchronize();
            long blocksTicks = Stopwatch.GetTimestamp() - blocksStart;
            Console.WriteLine(" done");

            // 5. Post-LayerNorm
            var postNormed = LayerNormOp(blockOrdered, "v.post_ln.weight", "v.post_ln.bias");
            blockOrdered.Dispose();

            // 6. Spatial merge + projection
            long projStart = Stopwatch.GetTimestamp();
            int mergedPatches = numPatches / (_spatialMergeSize * _spatialMergeSize);
            int mergedDim = _hiddenSize * _spatialMergeSize * _spatialMergeSize;

            using var merged = postNormed.View(mergedPatches, mergedDim);
            var mergedContig = Ops.NewContiguous(merged);
            postNormed.Dispose();

            using var fc1 = LinearForwardWithBias(mergedContig, "mm.0.weight", "mm.0.bias");
            mergedContig.Dispose();
            ApplyVisionMergerGelu(fc1);

            var projected = LinearForwardWithBias(fc1, "mm.2.weight", "mm.2.bias");

            // The direct-CUDA path only *queues* its kernels, so without this the
            // numbers below would report launch cost (tens of ms) rather than
            // encode time. The caller consumes the embeddings immediately, so the
            // work has to complete here regardless.
            if (_cudaDirect && _allocator is TensorSharp.Cuda.CudaAllocator cudaAllocator)
                cudaAllocator.Synchronize();
            long projTicks = Stopwatch.GetTimestamp() - projStart;

            double msPerTick = 1000.0 / Stopwatch.Frequency;
            double totalMs = (Stopwatch.GetTimestamp() - encodeStart) * msPerTick;
            Console.WriteLine($"  Vision encode: {totalMs:F0} ms total " +
                $"(patchEmbed {patchEmbedTicks * msPerTick:F0} ms, " +
                $"blocks {blocksTicks * msPerTick:F0} ms, " +
                $"proj {projTicks * msPerTick:F0} ms), " +
                $"{numPatches} patches -> {mergedPatches} tokens");

            DumpProjection(projected);
            return projected;
        }

        // Validation aid: TS_QWEN_VISION_DUMP=<dir> writes each image's projected
        // embeddings as an int32 element count followed by float32 values, the format
        // eng/validation/compare-vision-embeddings.py reads.
        private static readonly string s_projectionDumpDir = Environment.GetEnvironmentVariable("TS_QWEN_VISION_DUMP");
        private static int s_projectionDumpIndex;

        private static void DumpProjection(Tensor projected)
        {
            if (string.IsNullOrEmpty(s_projectionDumpDir))
                return;
            int count = checked((int)projected.ElementCount());
            float[] values = projected.GetElementsAsFloat(count);
            System.IO.Directory.CreateDirectory(s_projectionDumpDir);
            string path = System.IO.Path.Combine(s_projectionDumpDir,
                $"vision-{System.Threading.Interlocked.Increment(ref s_projectionDumpIndex):D3}.f32");
            using var stream = System.IO.File.Create(path);
            stream.Write(BitConverter.GetBytes(count));
            stream.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()));
        }

        /// <summary>
        /// Conv2D patch embedding with combined temporal weights.
        /// Output in spatial-merge block order: [numPatches, hiddenSize].
        ///
        /// Reformulated as a GEMM (im2col + matmul) so the heavy compute can run on the GPU
        /// when available. The im2col packing itself is parallelised on the CPU using SIMD
        /// per-channel row copies. This is dramatically faster than the original quintuple
        /// nested loop (single-threaded scalar) implementation, especially on Apple Silicon
        /// where matmul saturates the unified-memory bandwidth.
        ///
        /// The im2col rows are emitted in block order (see
        /// <see cref="GetOrCreateBlockOrder"/>) rather than raster order, so the
        /// encoder never needs a separate reorder pass over the embedded patches.
        /// </summary>
        private unsafe Tensor PatchEmbed(float[] pixelValues, float[] secondFrame, int imgH, int imgW, int gridH, int gridW)
        {
            int numPatches = gridH * gridW;
            int C = 3;
            int P = _patchSize;
            int patchStride = C * P * P;
            // A video pair is one im2col row of BOTH frames' patches side by side
            // ([frame0 C*P*P | frame1 C*P*P]) against the two temporal conv slices
            // concatenated the same way, which is conv3d with kernel (2, P, P) over
            // the stacked frames. A still image keeps the summed (combined) slice.
            int frames = secondFrame != null ? 2 : 1;
            int rowStride = frames * patchStride;

            string wName = secondFrame != null
                ? "v.patch_embd.temporal"
                : _weights.ContainsKey("v.patch_embd.combined") ? "v.patch_embd.combined" : "v.patch_embd.weight";
            Tensor convWeight = secondFrame != null
                ? GetOrCreateTemporalPatchWeight(patchStride)
                : _weights[wName];
            // convWeight shape (post-load reverse): [hiddenSize, C, P, P]. We view it as a
            // 2D matrix [hiddenSize, patchStride] for the matmul. This relies on the weight
            // being stored row-major in C * P * P element order per output channel, which is
            // how PyTorch / GGUF lay out conv2d weights.
            string biasName = "v.patch_embd.bias";

            Tensor weightView2D = GetOrCreatePatchEmbedWeight2D(convWeight, wName, rowStride);
            Tensor weightT = UseCpuLinear ? null : GetOrCreatePatchEmbedTransposed(weightView2D, wName);

            // Build im2col matrix [numPatches, rowStride] in parallel.
            int[] blockOrder = GetOrCreateBlockOrder(gridH, gridW);
            var im2col = new Tensor(_allocator, DType.Float32, numPatches, rowStride);
            using (var staging = new HostStaging(im2col, _cudaDirect, _patchStaging))
            {
                float* im2colPtr = staging.Ptr;

                // Capture pointer locally since pixelValues is a managed array - we pin once
                // via fixed at the top so the inner Parallel.For lambda can share the address.
                fixed (float* pixSrc = pixelValues)
                fixed (float* pixSrc2 = secondFrame)
                fixed (int* orderSrc = blockOrder)
                {
                    long pixSrcL = (long)pixSrc;
                    long pixSrc2L = (long)pixSrc2;
                    long orderSrcL = (long)orderSrc;
                    Parallel.For(0, gridH, brow =>
                    {
                        int* order = (int*)orderSrcL;
                        for (int col = 0; col < gridW; col++)
                        {
                            // Destination row is block-ordered; the raster patch it
                            // pulls from is order[destIdx].
                            int destIdx = brow * gridW + col;
                            int rasterIdx = order[destIdx];
                            int py = rasterIdx / gridW;
                            int px = rasterIdx - py * gridW;
                            float* outRow = im2colPtr + (long)destIdx * rowStride;
                            int yBase = py * P;
                            int xBase = px * P;

                            for (int f = 0; f < frames; f++)
                            {
                                float* pixSrcLocal = (float*)(f == 0 ? pixSrcL : pixSrc2L);
                                float* frameRow = outRow + (long)f * patchStride;
                                for (int c = 0; c < C; c++)
                                {
                                    long imgChannelOffset = (long)c * imgH * imgW;
                                    long outChannelOffset = (long)c * P * P;
                                    for (int ky = 0; ky < P; ky++)
                                    {
                                        int imgY = yBase + ky;
                                        long srcOffset = imgChannelOffset + (long)imgY * imgW + xBase;
                                        long dstOffset = outChannelOffset + (long)ky * P;
                                        Buffer.MemoryCopy(pixSrcLocal + srcOffset, frameRow + dstOffset,
                                            P * sizeof(float), P * sizeof(float));
                                    }
                                }
                            }
                        }
                    });
                }
            }

            // result = im2col @ weight^T  (+ bias if present)
            if (UseCpuLinear)
            {
                _weights.TryGetValue(biasName, out var cpuBias);
                var embedded = CpuLinear(im2col, wName + ".2d", weightView2D, cpuBias);
                im2col.Dispose();
                return embedded;
            }
            int outDim = (int)weightView2D.Sizes[0];
            var result = new Tensor(_allocator, DType.Float32, numPatches, outDim);
            // The vision tower's GEMMs (patch embedding, LinearForwardWithBias, attention) take half operands
            // by name on direct CUDA (HalfOperandGemm), as ggml runs an F16 mmproj: exact F32 is 2.8x on
            // the projections.
            HalfOperandGemm.Addmm(result, 0, result, 1.0f, im2col, weightT);
            im2col.Dispose();

            if (_weights.TryGetValue(biasName, out var bias))
                Ops.Add(result, result, bias);

            return result;
        }

        /// <summary>
        /// Host write buffer for a tensor that may live in device memory. On the
        /// direct-CUDA backend, checking out a raw host pointer (PtrAtElement)
        /// first synchronously copies the tensor's uninitialized device bytes back
        /// to the host; for a write-only fill that copy is pure waste. Staging in a
        /// pinned array and pushing it with a single bulk CopyToStorage skips it.
        /// On host-resident allocators the tensor's own buffer is used directly.
        /// </summary>
        /// <summary>A pinned staging buffer kept across encodes (they serialize).</summary>
        private sealed class StagingBuffer
        {
            public float[] Data;
        }

        private readonly StagingBuffer _patchStaging = new();

        private sealed unsafe class HostStaging : IDisposable
        {
            private readonly Tensor _tensor;
            private readonly float[] _buffer;
            private readonly bool _direct;
            private System.Runtime.InteropServices.GCHandle _handle;

            public float* Ptr { get; }

            /// <param name="reuse">For a CUDA tensor: a pinned buffer kept across calls, filled and
            /// then copied straight to the tensor's device memory. A fresh 25 MB array and the
            /// storage's fresh host mirror per screenshot cost page faults and a second copy.</param>
            public HostStaging(Tensor tensor, bool stageOnHost, StagingBuffer reuse = null)
            {
                _tensor = tensor;
                if (!stageOnHost)
                {
                    Ptr = TensorComputePrimitives.GetFloatPointer(tensor);
                    return;
                }
                if (reuse != null && tensor.Storage is TensorSharp.Cuda.CudaStorage)
                {
                    if (reuse.Data == null || reuse.Data.Length < tensor.ElementCount())
                        reuse.Data = GC.AllocateUninitializedArray<float>(checked((int)tensor.ElementCount()), pinned: true);
                    _buffer = reuse.Data;
                    _direct = true;
                    fixed (float* p = _buffer)
                        Ptr = p;   // a pinned-heap array never moves
                    return;
                }

                _buffer = new float[tensor.ElementCount()];
                _handle = System.Runtime.InteropServices.GCHandle.Alloc(
                    _buffer, System.Runtime.InteropServices.GCHandleType.Pinned);
                Ptr = (float*)_handle.AddrOfPinnedObject();
            }

            public void Dispose()
            {
                if (_buffer == null)
                    return;
                long bytes = _tensor.ElementCount() * sizeof(float);
                if (_direct)
                {
                    ((TensorSharp.Cuda.CudaStorage)_tensor.Storage).CopyToDevice(_tensor.StorageOffset, (IntPtr)Ptr, bytes);
                    return;
                }
                _tensor.Storage.CopyToStorage(_tensor.StorageOffset, _handle.AddrOfPinnedObject(), bytes);
                _handle.Free();
            }
        }

        /// <summary>
        /// The two temporal conv slices side by side as one [hiddenSize, 2 * C * P * P]
        /// matrix, the weight a video pair's im2col row multiplies. Built once.
        /// </summary>
        private Tensor GetOrCreateTemporalPatchWeight(int patchStride)
        {
            const string key = "v.patch_embd.temporal";
            if (_weights.TryGetValue(key, out var cached))
                return cached;

            var w0 = _weights["v.patch_embd.weight"];
            var w1 = _weights["v.patch_embd.weight.1"];
            int outDim = (int)w0.Sizes[0];
            float[] a = w0.GetElementsAsFloat(outDim * patchStride);
            float[] b = w1.GetElementsAsFloat(outDim * patchStride);
            float[] rows = new float[(long)outDim * 2 * patchStride];
            for (int o = 0; o < outDim; o++)
            {
                Array.Copy(a, (long)o * patchStride, rows, (long)o * 2 * patchStride, patchStride);
                Array.Copy(b, (long)o * patchStride, rows, (long)o * 2 * patchStride + patchStride, patchStride);
            }
            var temporal = new Tensor(_allocator, DType.Float32, outDim, 2 * patchStride);
            temporal.SetElementsAsFloat(rows);
            _weights[key] = temporal;
            return temporal;
        }

        private Tensor GetOrCreatePatchEmbedWeight2D(Tensor convWeight, string weightName, int patchStride)
        {
            string key = weightName + ".2d";
            if (_transposedWeights.TryGetValue(key, out var cached))
                return cached;

            int outDim = (int)convWeight.Sizes[0];
            // Reshape the 4D conv weight [outDim, C, P, P] into a 2D matrix [outDim, patchStride]
            // through a contiguous copy. This is a one-time allocation.
            Tensor flat = new Tensor(_allocator, DType.Float32, outDim, patchStride);
            unsafe
            {
                float* src = GetFloatPtr(convWeight);
                float* dst = GetFloatPtr(flat);
                long bytes = (long)outDim * patchStride * sizeof(float);
                Buffer.MemoryCopy(src, dst, bytes, bytes);
            }

            _transposedWeights[key] = flat;
            return flat;
        }

        private Tensor GetOrCreatePatchEmbedTransposed(Tensor weight2D, string weightName)
        {
            string key = weightName + ".2d.T";
            if (_transposedWeights.TryGetValue(key, out var cached))
                return cached;

            Tensor result;
            if (_cudaDirect)
            {
                result = HostTranspose2D(weight2D);
            }
            else
            {
                using var t = weight2D.Transpose();
                result = Ops.NewContiguous(t);
            }

            _transposedWeights[key] = result;
            return result;
        }

        /// <summary>
        /// Add bilinearly-interpolated position embeddings (in block order, matching
        /// the patch-embed output).
        /// </summary>
        private void AddPositionEmbedding(Tensor hidden, int gridH, int gridW)
        {
            Ops.Add(hidden, hidden, GetOrCreatePositionEmbedding(gridH, gridW));
        }

        /// <summary>
        /// Permutation from spatial-merge block order to raster (h, w) order:
        /// blockOrder[i] is the raster patch index that lands at block-order row i.
        /// Blocks are mergeSize x mergeSize groups iterated in raster order; within
        /// a group the order is (mh, mw). This is the same enumeration the RoPE
        /// coordinate tables use, so patch-embed rows, position embeddings and RoPE
        /// positions all agree.
        /// </summary>
        private int[] GetOrCreateBlockOrder(int gridH, int gridW)
        {
            long key = ((long)gridH << 32) | (uint)gridW;
            if (_blockOrderCache.TryGetValue(key, out var cached))
                return cached;

            int merge = _spatialMergeSize;
            var order = new int[gridH * gridW];
            int idx = 0;
            for (int bh = 0; bh < gridH; bh += merge)
            {
                for (int bw = 0; bw < gridW; bw += merge)
                {
                    for (int mh = 0; mh < merge; mh++)
                    {
                        for (int mw = 0; mw < merge; mw++)
                            order[idx++] = (bh + mh) * gridW + (bw + mw);
                    }
                }
            }

            _blockOrderCache[key] = order;
            return order;
        }

        // TS_QWEN35_VENC_TRACE=1 prints a checksum of the residual stream at every
        // encoder stage. Used to localize a numeric divergence between backends
        // (run the same image through two allocators and diff the first stage whose
        // checksum differs). Forces a host read, so it is debug-only.
        private static readonly bool s_traceEnabled =
            Environment.GetEnvironmentVariable("TS_QWEN35_VENC_TRACE") == "1";

        private static void Trace(string label, Tensor t)
        {
            if (!s_traceEnabled || t == null)
                return;

            using var contig = t.IsContiguous() ? null : Ops.NewContiguous(t);
            Tensor src = contig ?? t;
            int n = (int)src.ElementCount();
            float[] data = src.GetElementsAsFloat(n);
            double sum = 0, sumsq = 0;
            float min = float.MaxValue, max = float.MinValue;
            for (int i = 0; i < n; i++)
            {
                float v = data[i];
                sum += v;
                sumsq += (double)v * v;
                if (v < min) min = v;
                if (v > max) max = v;
            }
            Console.WriteLine($"[venc-trace] {label,-28} shape={string.Join("x", src.Sizes.ToArray())} " +
                $"sum={sum:F4} sumsq={sumsq:F4} min={min:F5} max={max:F5} first={data[0]:F6},{data[1]:F6},{data[2]:F6}");
        }

        // One-shot degrade notices: these fused paths used to fall back silently,
        // leaving image prefill on the per-op chain with no trace of why it was slow.
        private bool _wholeEncoderFusedWarned;
        private bool _fusedVisionAttnWarned;
        private bool _fusedVisionMlpWarned;

        /// <summary>
        /// Run every encoder block as ONE device-resident GGML graph
        /// (<see cref="GgmlBasicOps.Qwen35VisionEncoder"/>). Collects the per-block
        /// F32 weights into block-major arrays and dispatches once. Returns false
        /// (→ caller runs the per-block loop) if any weight is missing or the native
        /// path declines.
        /// </summary>
        private bool TryWholeEncoderFused(Tensor hidden, int numPatches, int headDim, int halfDim,
            float[] cosTable, float[] sinTable, int firstBlock = 0, int blockCount = -1)
        {
            if (!TryCollectBlockWeights(firstBlock, blockCount < 0 ? _blockCount : blockCount, out var w))
                return false;
            // Fuse all blocks while gallocr reuses their activation storage. On
            // CUDA the default native attention uses bounded F32 score tiles
            // and ordered writes into one output; CPU/Metal use upstream flash.
            // TS_QWEN_VISION_F32=1 selects the owned streaming F32 CUDA kernel
            // for 72-wide heads. Both CUDA paths avoid a full quadratic score
            // allocation, but the ~1.6 GB of resident encoder weights and the
            // language model's resident buffers can still cause WDDM paging.
            float attnScale = 1f / MathF.Sqrt(headDim);
            try
            {
                bool ok = GgmlBasicOps.Qwen35VisionEncoder(hidden, _eps, attnScale,
                    numPatches, _numHeads, headDim, halfDim, cosTable, sinTable,
                    w.Ln1W, w.Ln1B, w.QkvW, w.QkvB, w.OutW, w.OutB, w.Ln2W, w.Ln2B, w.UpW, w.UpB, w.DownW, w.DownB,
                    geluErf: UseFusedVision21);
                if (ok)
                    _hostModel?.YieldGpuComputeLock();
                return ok;
            }
            // A stop from the yield (the model is being unloaded) is not a kernel failure:
            // falling back to the unfused path would keep encoding on a retiring model.
            catch (Exception e) when (e is not OperationCanceledException and not ModelUnloadedException)
            {
                if (!_wholeEncoderFusedWarned)
                {
                    _wholeEncoderFusedWarned = true;
                    Console.Error.WriteLine(
                        $"[qwen35-vision] whole-encoder fused graph failed ({e.Message}); " +
                        "falling back to the per-block encoder (5-15x slower image prefill). Reported once.");
                }
                return false;
            }
        }

        /// <summary>
        /// The whole encoder and the post-LN spatial merger as one graph, returning the
        /// projected [merged, out] rows; null when a weight is missing or the native path
        /// declines, leaving <paramref name="hidden"/> untouched for the unmerged path.
        /// The separate merger ran post-LN, a contiguous copy and two linears as host-
        /// dispatched ops (~55 ms of a ~245 ms 4032-patch encode on CUDA).
        /// </summary>
        /// <param name="withTaps">Also run the DeepStack mergers in the same graph and return [merged, out * (1 + taps)] rows
        /// (<see cref="ConcatenateDeepStack"/>); null when the native library cannot, so the caller fuses block ranges.</param>
        /// <param name="images">Stacked same-sized images in <paramref name="hidden"/>, <paramref name="numPatches"/> rows
        /// each (attention stays within an image); above 1, null when the backend cannot batch them, so the caller encodes
        /// one at a time.</param>
        private Tensor TryWholeEncoderMerged(Tensor hidden, int numPatches, int headDim, int halfDim,
            RopeCache rope, bool withTaps = false, int images = 1)
        {
            if (s_mergedEncoderDisabled || (withTaps ? _mergedTapsFailed : _mergedEncoderFailed)
                || (images > 1 && (_batchedEncoderFailed || s_ropeTables))
                || !TryCollectBlockWeights(0, _blockCount, out var w)
                || !_weights.TryGetValue("v.post_ln.weight", out var postW) || !_weights.TryGetValue("v.post_ln.bias", out var postB)
                || !_weights.TryGetValue("mm.0.weight", out var fc1W) || !_weights.TryGetValue("mm.0.bias", out var fc1B)
                || !_weights.TryGetValue("mm.2.weight", out var fc2W) || !_weights.TryGetValue("mm.2.bias", out var fc2B))
                return null;
            int unit = _spatialMergeSize * _spatialMergeSize;
            if (numPatches % unit != 0)
                return null;
            GgmlBasicOps.VisionDeepStackTaps taps = null;
            if (withTaps)
            {
                int n = _deepStackBlocks.Length;
                var lnW = new Tensor[n]; var lnB = new Tensor[n]; var tapFc1W = new Tensor[n]; var tapFc1B = new Tensor[n];
                var tapFc2W = new Tensor[n]; var tapFc2B = new Tensor[n];
                for (int i = 0; i < n; i++)
                {
                    string p = $"v.deepstack.{_deepStackBlocks[i]}";
                    if (!_weights.TryGetValue(p + ".norm.weight", out lnW[i]) || !_weights.TryGetValue(p + ".norm.bias", out lnB[i])
                        || !_weights.TryGetValue(p + ".fc1.weight", out tapFc1W[i]) || !_weights.TryGetValue(p + ".fc1.bias", out tapFc1B[i])
                        || !_weights.TryGetValue(p + ".fc2.weight", out tapFc2W[i]) || !_weights.TryGetValue(p + ".fc2.bias", out tapFc2B[i]))
                        return null;
                }
                if (UseF16Linears)
                {
                    tapFc1W = Array.ConvertAll(tapFc1W, F16Linear);
                    tapFc2W = Array.ConvertAll(tapFc2W, F16Linear);
                }
                taps = new GgmlBasicOps.VisionDeepStackTaps(_deepStackBlocks, lnW, lnB, tapFc1W, tapFc1B, tapFc2W, tapFc2B);
            }
            if (UseF16Linears)
            {
                w = w with
                {
                    QkvW = Array.ConvertAll(w.QkvW, F16Linear), OutW = Array.ConvertAll(w.OutW, F16Linear),
                    UpW = Array.ConvertAll(w.UpW, F16Linear), DownW = Array.ConvertAll(w.DownW, F16Linear),
                };
                fc1W = F16Linear(fc1W);
                fc2W = F16Linear(fc2W);
            }
            int width = (int)fc2W.Sizes[0] * (1 + (taps?.Blocks.Length ?? 0));
            var projected = new Tensor(_allocator, DType.Float32, (long)images * numPatches / unit, width);
            bool ok = false;
            try
            {
                ok = GgmlBasicOps.Qwen35VisionEncoderMerged(hidden, projected, _eps, 1f / MathF.Sqrt(headDim),
                    numPatches, _numHeads, headDim, halfDim, rope.CosTable, rope.SinTable,
                    w.Ln1W, w.Ln1B, w.QkvW, w.QkvB, w.OutW, w.OutB, w.Ln2W, w.Ln2B, w.UpW, w.UpB, w.DownW, w.DownB,
                    UseFusedVision21, postW, postB, fc1W, fc1B, fc2W, fc2B, unit,
                    // ApplyVisionMergerGelu: erf when configured, or on the Qwen-Image tower.
                    _mergerGeluErf || _qwenImage21, taps,
                    images, s_ropeTables ? null : rope.Positions, _ropeTheta);
                if (!ok && images > 1)
                {
                    // A batch the backend declines (its attention cannot keep the images apart, or the graph does not
                    // fit) leaves the single-image path as it was.
                    if (!_batchedEncoderFailed)
                        Console.Error.WriteLine("[qwen35-vision] batched encoder graph declined (" +
                            GgmlBasicOps.LastNativeError("no diagnostic") + "); encoding video pairs one at a time. Reported once.");
                    _batchedEncoderFailed = true;
                }
                else if (!ok && withTaps && !_mergedTapsFailed)
                {
                    _mergedTapsFailed = true;
                    Console.Error.WriteLine("[qwen35-vision] merged encoder graph with DeepStack declined (" +
                        GgmlBasicOps.LastNativeError("no diagnostic") + "); fusing block ranges between the taps. Reported once.");
                }
                else if (!ok && !withTaps && !_mergedEncoderFailed)
                {
                    _mergedEncoderFailed = true;
                    Console.Error.WriteLine("[qwen35-vision] merged encoder graph declined (" +
                        GgmlBasicOps.LastNativeError("no diagnostic") + "); using the separate merger. Reported once.");
                }
                if (ok)
                    _hostModel?.YieldGpuComputeLock();
                return ok ? projected : null;
            }
            finally
            {
                if (!ok) projected.Dispose();
            }
        }

        private static readonly bool s_mergedEncoderDisabled =
            Environment.GetEnvironmentVariable("TS_QWEN_VISION_MERGED") == "0";

        // The merged graph rotates Q and K with ggml's vision rope (one op each, straight from the QKV projection) and
        // can stack video pairs; TS_QWEN_VISION_ROPE=tables keeps the cos/sin-table rotation and one pair per graph.
        private static readonly bool s_ropeTables =
            string.Equals(Environment.GetEnvironmentVariable("TS_QWEN_VISION_ROPE"), "tables", StringComparison.OrdinalIgnoreCase);

        private bool _batchedEncoderFailed;

        // F16 copies of the linear weights for the merged CUDA graph (half the resident weight memory; attention,
        // norms and biases stay F32). Where the graph runs on the fused-op backend (TensorSharp's tensor-core vision
        // attention), each linear is one cuBLASLt GEMM on F16 operands with F32 accumulation and the bias, tanh GELU and
        // residual in its epilogue (tsg_linear_f16): a 2,880-patch Qwen3-VL frame pair took 114 ms instead of 167 ms,
        // within 1.8e-3 relative L2 of the managed CPU tower (1.7e-3 with F32 linears). Elsewhere ggml widens the
        // weights back to F32. On by default on GGML CUDA; TS_QWEN_VISION_F16=0 keeps F32 linears.
        private bool UseF16Linears => _allocator is TensorSharp.GGML.GgmlAllocator ggml
            && ggml.Context.BackendType == TensorSharp.GGML.GgmlBackendType.Cuda
            && Environment.GetEnvironmentVariable("TS_QWEN_VISION_F16") != "0";

        private readonly Dictionary<Tensor, Tensor> _f16Linears = new();

        private unsafe Tensor F16Linear(Tensor weight)
        {
            if (_f16Linears.TryGetValue(weight, out var cached))
                return cached;
            var half = new Tensor(_allocator, DType.Float16, weight.Sizes);
            long count = weight.ElementCount();
            float* src = GetFloatPtr(weight);
            ushort* dst = (ushort*)TensorComputePrimitives.GetStoragePointer(half);
            long s = (long)src, d = (long)dst;
            System.Threading.Tasks.Parallel.For(0L, (count + 65535) / 65536, block =>
            {
                long start = block * 65536, end = Math.Min(count, start + 65536);
                for (long i = start; i < end; i++)
                    ((ushort*)d)[i] = BitConverter.HalfToUInt16Bits((System.Half)((float*)s)[i]);
            });
            _f16Linears[weight] = half;
            return half;
        }
        private bool _mergedEncoderFailed;
        private bool _mergedTapsFailed;

        private readonly record struct BlockWeights(
            Tensor[] Ln1W, Tensor[] Ln1B, Tensor[] QkvW, Tensor[] QkvB, Tensor[] OutW, Tensor[] OutB,
            Tensor[] Ln2W, Tensor[] Ln2B, Tensor[] UpW, Tensor[] UpB, Tensor[] DownW, Tensor[] DownB);

        private bool TryCollectBlockWeights(int firstBlock, int n, out BlockWeights weights)
        {
            weights = default;
            var ln1W = new Tensor[n]; var ln1B = new Tensor[n];
            var qkvW = new Tensor[n]; var qkvB = new Tensor[n];
            var outW = new Tensor[n]; var outB = new Tensor[n];
            var ln2W = new Tensor[n]; var ln2B = new Tensor[n];
            var upW = new Tensor[n]; var upB = new Tensor[n];
            var downW = new Tensor[n]; var downB = new Tensor[n];

            for (int i = 0; i < n; i++)
            {
                string p = _blockPrefixes[firstBlock + i];
                if (!_weights.TryGetValue($"{p}.ln1.weight", out ln1W[i]) ||
                    !_weights.TryGetValue($"{p}.ln1.bias", out ln1B[i]) ||
                    !_weights.TryGetValue($"{p}.attn_qkv.weight", out qkvW[i]) ||
                    !_weights.TryGetValue($"{p}.attn_qkv.bias", out qkvB[i]) ||
                    !_weights.TryGetValue($"{p}.attn_out.weight", out outW[i]) ||
                    !_weights.TryGetValue($"{p}.attn_out.bias", out outB[i]) ||
                    !_weights.TryGetValue($"{p}.ln2.weight", out ln2W[i]) ||
                    !_weights.TryGetValue($"{p}.ln2.bias", out ln2B[i]) ||
                    !_weights.TryGetValue($"{p}.ffn_up.weight", out upW[i]) ||
                    !_weights.TryGetValue($"{p}.ffn_up.bias", out upB[i]) ||
                    !_weights.TryGetValue($"{p}.ffn_down.weight", out downW[i]) ||
                    !_weights.TryGetValue($"{p}.ffn_down.bias", out downB[i]))
                    return false;
            }
            weights = new BlockWeights(ln1W, ln1B, qkvW, qkvB, outW, outB, ln2W, ln2B, upW, upB, downW, downB);
            return true;
        }

        private Tensor EncoderBlock(Tensor hidden, int blockIdx, int numPatches, int headDim,
            int halfDim, float[] cosTable, float[] sinTable)
        {
            string prefix = _blockPrefixes[blockIdx];
            float attnScale = 1f / MathF.Sqrt(headDim);

            // Fully fused attention path: LN + QKV + RoPE + SDPA + out + residual in one dispatch.
            bool fusedAttn = false;
            if (_useNativeAttention
                && _weights.TryGetValue($"{prefix}.ln1.weight", out var ln1W)
                && _weights.TryGetValue($"{prefix}.ln1.bias", out var ln1B)
                && _weights.TryGetValue($"{prefix}.attn_qkv.weight", out var qkvW)
                && _weights.TryGetValue($"{prefix}.attn_qkv.bias", out var qkvB)
                && _weights.TryGetValue($"{prefix}.attn_out.weight", out var outW)
                && _weights.TryGetValue($"{prefix}.attn_out.bias", out var outB))
            {
                try
                {
                    GgmlBasicOps.FusedVisionAttention(hidden, ln1W, ln1B, _eps,
                        qkvW, qkvB, outW, outB,
                        cosTable, sinTable, numPatches, _numHeads, headDim, halfDim, attnScale);
                    fusedAttn = true;
                }
                catch (Exception e)
                {
                    fusedAttn = false;
                    if (!_fusedVisionAttnWarned)
                    {
                        _fusedVisionAttnWarned = true;
                        Console.Error.WriteLine(
                            $"[qwen35-vision] FusedVisionAttention failed ({e.Message}); " +
                            "using the managed split + RoPE + SDPA chain instead " +
                            "(significantly slower image prefill). Reported once.");
                    }
                }
            }

            if (!fusedAttn)
            {
                var ln1 = LayerNormOp(hidden, $"{prefix}.ln1.weight", $"{prefix}.ln1.bias");
                Trace($"{prefix}.ln1", ln1);
                var attnOut = VisionSelfAttention(ln1, prefix, numPatches, headDim, halfDim,
                    cosTable, sinTable);
                ln1.Dispose();
                Trace($"{prefix}.attnOut", attnOut);
                Ops.Add(hidden, attnOut, hidden);
                attnOut.Dispose();
            }
            Trace($"{prefix}.postAttn", hidden);

            // Fused MLP path: LayerNorm + up + GELU + down + residual in one GPU dispatch.
            if (!_qwenImage21 && _useNativeAttention
                && _weights.TryGetValue($"{prefix}.ln2.weight", out var ln2W)
                && _weights.TryGetValue($"{prefix}.ln2.bias", out var ln2B)
                && _weights.TryGetValue($"{prefix}.ffn_up.weight", out var upW)
                && _weights.TryGetValue($"{prefix}.ffn_up.bias", out var upB)
                && _weights.TryGetValue($"{prefix}.ffn_down.weight", out var downW)
                && _weights.TryGetValue($"{prefix}.ffn_down.bias", out var downB))
            {
                try
                {
                    GgmlBasicOps.FusedVisionMLP(hidden, ln2W, ln2B, _eps, upW, upB, downW, downB);
                    return hidden;
                }
                catch (Exception e)
                {
                    // Fall back to unfused path on failure.
                    if (!_fusedVisionMlpWarned)
                    {
                        _fusedVisionMlpWarned = true;
                        Console.Error.WriteLine(
                            $"[qwen35-vision] FusedVisionMLP failed ({e.Message}); " +
                            "using the unfused LayerNorm + up/GELU/down chain instead " +
                            "(significantly slower image prefill). Reported once.");
                    }
                }
            }

            var ln2 = LayerNormOp(hidden, $"{prefix}.ln2.weight", $"{prefix}.ln2.bias");
            var mlpOut = VisionMLP(ln2, prefix);
            ln2.Dispose();

            Ops.Add(hidden, hidden, mlpOut);
            mlpOut.Dispose();

            return hidden;
        }

        /// <summary>
        /// Direct-CUDA self-attention: QKV split, RoPE, bidirectional attention and
        /// the output projection all run as device kernels, so nothing in the block
        /// touches a host pointer.
        ///
        /// The generic path below cannot be used here. Its RoPE and Q/K/V split go
        /// through raw host pointers, which on CudaStorage means a synchronous DtoH
        /// copy of the whole activation plus a re-upload on the next kernel — twice
        /// per encoder block — and its fallback attention materializes an
        /// O(numPatches^2) score tensor per head.
        /// </summary>
        private Tensor CudaSelfAttention(Tensor qkv, string prefix, int numPatches,
            int headDim, int halfDim, float[] cosTable, float[] sinTable)
        {
            Tensor q, k, v;
            using (var qView = qkv.Narrow(1, 0, _hiddenSize))
            using (var kView = qkv.Narrow(1, _hiddenSize, _hiddenSize))
            using (var vView = qkv.Narrow(1, 2 * _hiddenSize, _hiddenSize))
            {
                q = Ops.NewContiguous(qView);
                k = Ops.NewContiguous(kView);
                v = Ops.NewContiguous(vView);
            }

            try
            {
                var rope = GetOrCreateRopeDeviceTables(numPatches, halfDim, cosTable, sinTable);
                bool roped =
                    TensorSharp.Cuda.CudaFusedOps.TryNeoxRopeFlat(q, rope.Cos, rope.Sin, _numHeads, numPatches, headDim, halfDim) &&
                    TensorSharp.Cuda.CudaFusedOps.TryNeoxRopeFlat(k, rope.Cos, rope.Sin, _numHeads, numPatches, headDim, halfDim);
                if (!roped)
                {
                    ApplyVisionRoPE(q, numPatches, headDim, halfDim, cosTable, sinTable);
                    ApplyVisionRoPE(k, numPatches, headDim, halfDim, cosTable, sinTable);
                }

                float scale = 1f / MathF.Sqrt(headDim);
                var attn = new Tensor(_allocator, DType.Float32, numPatches, _hiddenSize);
                try
                {
                    if (!TensorSharp.Cuda.CudaFusedOps.TryVisionAttention(
                            attn, q, k, v, _numHeads, numPatches, headDim, scale))
                    {
                        // No specialized kernel for this head dim: the generic SDPA
                        // kernel takes the same [1, seq, heads, dim] layout.
                        using var q4 = q.View(1, numPatches, _numHeads, headDim);
                        using var k4 = k.View(1, numPatches, _numHeads, headDim);
                        using var v4 = v.View(1, numPatches, _numHeads, headDim);
                        using var out4 = attn.View(1, numPatches, _numHeads, headDim);
                        Ops.ScaledDotProductAttention(out4, q4, k4, v4, null, scale);
                    }

                    return LinearForwardWithBias(attn, $"{prefix}.attn_out.weight", $"{prefix}.attn_out.bias");
                }
                finally
                {
                    attn.Dispose();
                }
            }
            finally
            {
                q.Dispose();
                k.Dispose();
                v.Dispose();
            }
        }

        /// <summary>
        /// Upload the block-order RoPE cos/sin tables once per image geometry so the
        /// per-block RoPE runs from device memory.
        /// </summary>
        private (Tensor Cos, Tensor Sin) GetOrCreateRopeDeviceTables(int numPatches, int halfDim,
            float[] cosTable, float[] sinTable)
        {
            long key = ((long)numPatches << 32) | (uint)halfDim;
            if (!_ropeDeviceCache.TryGetValue(key, out var tables))
            {
                var cos = new Tensor(_allocator, DType.Float32, numPatches, halfDim);
                var sin = new Tensor(_allocator, DType.Float32, numPatches, halfDim);
                cos.SetElementsAsFloat(cosTable);
                sin.SetElementsAsFloat(sinTable);
                tables = (cos, sin);
                _ropeDeviceCache[key] = tables;
            }

            return tables;
        }

        /// <summary>
        /// Vision self-attention with fused QKV and RoPE.
        ///
        /// When on GPU (native attention), uses Narrow+NewContiguous to keep data on-device
        /// and avoid CPU<->GPU round-trips. When on CPU, uses a fused parallel
        /// Buffer.MemoryCopy pass to split Q/K/V in one sweep, eliminating three separate
        /// Narrow+NewContiguous allocations.
        /// </summary>
        private unsafe Tensor VisionSelfAttention(Tensor input, string prefix, int numPatches,
            int headDim, int halfDim, float[] cosTable, float[] sinTable)
        {
            using var qkv = LinearForwardWithBias(input, $"{prefix}.attn_qkv.weight", $"{prefix}.attn_qkv.bias");

            Tensor q, k, v;

            if (_cudaDirect)
                return CudaSelfAttention(qkv, prefix, numPatches, headDim, halfDim, cosTable, sinTable);

            if (_useNativeAttention)
            {
                // GPU path: split via tensor ops to keep data on device.
                using var qView = qkv.Narrow(1, 0, _hiddenSize);
                using var kView = qkv.Narrow(1, _hiddenSize, _hiddenSize);
                using var vView = qkv.Narrow(1, 2 * _hiddenSize, _hiddenSize);
                q = Ops.NewContiguous(qView);
                k = Ops.NewContiguous(kView);
                v = Ops.NewContiguous(vView);
            }
            else
            {
                // CPU path: fused parallel split avoids 3 separate alloc+copy passes.
                int hiddenSize = _hiddenSize;
                int tripleHidden = 3 * hiddenSize;
                q = new Tensor(_allocator, DType.Float32, numPatches, hiddenSize);
                k = new Tensor(_allocator, DType.Float32, numPatches, hiddenSize);
                v = new Tensor(_allocator, DType.Float32, numPatches, hiddenSize);

                float* qkvPtr = GetFloatPtr(qkv);
                float* qPtr = GetFloatPtr(q);
                float* kPtr = GetFloatPtr(k);
                float* vPtr = GetFloatPtr(v);
                long rowBytes = (long)hiddenSize * sizeof(float);

                Parallel.For(0, numPatches, p =>
                {
                    float* src = qkvPtr + (long)p * tripleHidden;
                    Buffer.MemoryCopy(src, qPtr + (long)p * hiddenSize, rowBytes, rowBytes);
                    Buffer.MemoryCopy(src + hiddenSize, kPtr + (long)p * hiddenSize, rowBytes, rowBytes);
                    Buffer.MemoryCopy(src + 2 * hiddenSize, vPtr + (long)p * hiddenSize, rowBytes, rowBytes);
                });
            }

            ApplyVisionRoPE(q, numPatches, headDim, halfDim, cosTable, sinTable);
            ApplyVisionRoPE(k, numPatches, headDim, halfDim, cosTable, sinTable);

            float scale = 1f / MathF.Sqrt(headDim);

            if (_useNativeAttention)
            {
                using var q4 = q.View(1, numPatches, _numHeads, headDim);
                using var k4 = k.View(1, numPatches, _numHeads, headDim);
                using var v4 = v.View(1, numPatches, _numHeads, headDim);
                using var attn4 = Ops.ScaledDotProductAttention(null, q4, k4, v4, null, scale);
                using var flat = attn4.View(numPatches, _hiddenSize);
                q.Dispose();
                k.Dispose();
                v.Dispose();
                return LinearForwardWithBias(flat, $"{prefix}.attn_out.weight", $"{prefix}.attn_out.bias");
            }

            if (UseCpuAttention)
            {
                // Pure-C# backend: attention straight from the seq-major projections on the
                // packed GEMM (QwenImage.CpuFullAttention) - no head-first copies and no
                // [heads, n, n] scores (at 4096 patches the generic path below was ~70% of
                // the whole encode).
                var merged = new Tensor(_allocator, DType.Float32, numPatches, _hiddenSize);
                try
                {
                    try
                    {
                        QwenImage.CpuFullAttention.Run(GetFloatPtr(q), GetFloatPtr(k), GetFloatPtr(v), GetFloatPtr(merged),
                            numPatches, _numHeads, headDim, scale, _cpuAttentionWorkspace);
                    }
                    finally
                    {
                        q.Dispose();
                        k.Dispose();
                        v.Dispose();
                    }
                    return LinearForwardWithBias(merged, $"{prefix}.attn_out.weight", $"{prefix}.attn_out.bias");
                }
                finally
                {
                    merged.Dispose();
                }
            }

            using var qR = q.View(numPatches, _numHeads, headDim);
            using var kR = k.View(numPatches, _numHeads, headDim);
            using var vR = v.View(numPatches, _numHeads, headDim);

            using var qT0 = qR.Transpose(0, 1);
            using var kT0 = kR.Transpose(0, 1);
            using var vT0 = vR.Transpose(0, 1);
            using var qHeads = Ops.NewContiguous(qT0);
            using var kHeads = Ops.NewContiguous(kT0);
            using var vHeads = Ops.NewContiguous(vT0);
            q.Dispose();
            k.Dispose();
            v.Dispose();

            using var kT = kHeads.Transpose(1, 2);

            // For large images (high numPatches) the [numHeads, numPatches,
            // numPatches] scores tensor exceeds the GPU's per-command-buffer
            // working memory and trips OOM (~4 GB at numPatches=8000+). Chunk
            // the query dimension whenever scores would exceed
            // AttentionChunkBudgetBytes so peak working memory stays bounded.
            int chunkSize = ComputeAttentionChunkSize(numPatches);
            if (chunkSize >= numPatches)
            {
                var scores = new Tensor(_allocator, DType.Float32, _numHeads, numPatches, numPatches);
                HalfOperandGemm.AddmmBatch(scores, 0, scores, scale, qHeads, kT);
                Ops.Softmax(scores, scores);

                var attnOutput = new Tensor(_allocator, DType.Float32, _numHeads, numPatches, headDim);
                HalfOperandGemm.AddmmBatch(attnOutput, 0, attnOutput, 1.0f, scores, vHeads);
                scores.Dispose();

                using var transposed = attnOutput.Transpose(0, 1);
                using var contiguous = Ops.NewContiguous(transposed);
                using var flatContig = contiguous.View(numPatches, _hiddenSize);
                attnOutput.Dispose();

                return LinearForwardWithBias(flatContig, $"{prefix}.attn_out.weight", $"{prefix}.attn_out.bias");
            }

            // Chunked path: stream Q in chunks. attnFinal is allocated in
            // seq-major [numPatches, _hiddenSize] layout so each chunk's rows
            // map to a contiguous Narrow(0, qOff, qLen) slice that we can write
            // into directly without a second transpose at the end.
            var attnFinal = new Tensor(_allocator, DType.Float32, numPatches, _hiddenSize);
            try
            {
                for (int qOff = 0; qOff < numPatches; qOff += chunkSize)
                {
                    int qLen = Math.Min(chunkSize, numPatches - qOff);

                    using var qChunkView = qHeads.Narrow(1, qOff, qLen);
                    using var qChunkContig = Ops.NewContiguous(qChunkView);

                    using var scoresChunk = new Tensor(_allocator, DType.Float32, _numHeads, qLen, numPatches);
                    HalfOperandGemm.AddmmBatch(scoresChunk, 0, scoresChunk, scale, qChunkContig, kT);
                    Ops.Softmax(scoresChunk, scoresChunk);

                    using var outChunkHeadFirst = new Tensor(_allocator, DType.Float32, _numHeads, qLen, headDim);
                    HalfOperandGemm.AddmmBatch(outChunkHeadFirst, 0, outChunkHeadFirst, 1.0f, scoresChunk, vHeads);

                    using var outChunkSeqMajor = outChunkHeadFirst.Transpose(0, 1);
                    using var outChunkContig = Ops.NewContiguous(outChunkSeqMajor);
                    using var outChunkFlat = outChunkContig.View(qLen, _hiddenSize);

                    using var attnSlice = attnFinal.Narrow(0, qOff, qLen);
                    Ops.Copy(attnSlice, outChunkFlat);

                    // Drain each chunk's graph before queuing the next so the
                    // scoresChunk allocation cycles in/out of GPU memory rather
                    // than accumulating across chunks.
                    MlxFusedOps.TryAsyncEvaluate(attnFinal);
                }

                return LinearForwardWithBias(attnFinal, $"{prefix}.attn_out.weight", $"{prefix}.attn_out.bias");
            }
            finally
            {
                attnFinal.Dispose();
            }
        }

        // Bound the [numHeads, chunkSize, numPatches] scores intermediate to
        // ~AttentionChunkBudgetBytes so a single attention compute fits in the
        // Metal command-buffer working set on Apple Silicon. Returns numPatches
        // unchanged when the un-chunked path already fits — keeps the existing
        // fast path active for typical image sizes.
        private const long AttentionChunkBudgetBytes = 256L * 1024 * 1024;
        private int ComputeAttentionChunkSize(int numPatches)
        {
            long perRowBytes = (long)_numHeads * numPatches * sizeof(float);
            if (perRowBytes <= 0)
                return numPatches;
            long maxRows = AttentionChunkBudgetBytes / perRowBytes;
            if (maxRows >= numPatches)
                return numPatches;
            // Keep chunks large enough that matmul stays GEMM-efficient.
            return (int)Math.Max(64, Math.Min(numPatches, maxRows));
        }

        /// <summary>
        /// Apply NeoX-style RoPE with 2D spatial position encoding.
        /// data: [numPatches, numHeads * headDim], cosTable/sinTable: [numPatches * halfDim].
        ///
        /// Parallelized across patches (independent) with SIMD vectorization along the
        /// halfDim dimension. For a typical 768px image with 2304 patches, 16 heads, and
        /// halfDim=36, this processes ~1.3M element pairs. The parallel+SIMD path is ~8-12x
        /// faster than the scalar triple-nested loop on Apple M-series.
        /// </summary>
        private unsafe void ApplyVisionRoPE(Tensor data, int numPatches, int headDim, int halfDim,
            float[] cosTable, float[] sinTable)
        {
            float* ptr = GetFloatPtr(data);
            int numHeads = _numHeads;
            int vLen = Vector<float>.Count;

            fixed (float* cosPtr = cosTable, sinPtr = sinTable)
            {
                long ptrL = (long)ptr;
                long cosPtrL = (long)cosPtr;
                long sinPtrL = (long)sinPtr;

                Parallel.For(0, numPatches, p =>
                {
                    float* dataPtr = (float*)ptrL;
                    float* cTbl = (float*)cosPtrL;
                    float* sTbl = (float*)sinPtrL;
                    int cosBase = p * halfDim;

                    for (int h = 0; h < numHeads; h++)
                    {
                        float* head = dataPtr + ((long)p * numHeads + h) * headDim;
                        float* head1 = head + halfDim;
                        float* cosRow = cTbl + cosBase;
                        float* sinRow = sTbl + cosBase;

                        int d = 0;
                        for (; d <= halfDim - vLen; d += vLen)
                        {
                            var x0 = TensorComputePrimitives.LoadVector(head + d);
                            var x1 = TensorComputePrimitives.LoadVector(head1 + d);
                            var cv = TensorComputePrimitives.LoadVector(cosRow + d);
                            var sv = TensorComputePrimitives.LoadVector(sinRow + d);
                            TensorComputePrimitives.StoreVector(head + d, x0 * cv - x1 * sv);
                            TensorComputePrimitives.StoreVector(head1 + d, x0 * sv + x1 * cv);
                        }
                        for (; d < halfDim; d++)
                        {
                            float x0 = head[d];
                            float x1 = head1[d];
                            head[d] = x0 * cosRow[d] - x1 * sinRow[d];
                            head1[d] = x0 * sinRow[d] + x1 * cosRow[d];
                        }
                    }
                });
            }
        }

        private Tensor VisionMLP(Tensor input, string prefix)
        {
            using var fc1Out = LinearForwardWithBias(input, $"{prefix}.ffn_up.weight", $"{prefix}.ffn_up.bias");
            ApplyVisionGelu(fc1Out);
            return LinearForwardWithBias(fc1Out, $"{prefix}.ffn_down.weight", $"{prefix}.ffn_down.bias");
        }

        private unsafe Tensor LinearForwardWithBias(Tensor input, string weightName, string biasName)
        {
            if (UseCpuLinear)
            {
                _weights.TryGetValue(biasName, out var cpuBias);
                return CpuLinear(input, weightName, null, cpuBias);
            }
            // On a GGML allocator the weight is passed as a transposed VIEW of its own
            // [out, in] rows, which is the layout ggml_mul_mat consumes: the native addmm
            // binds it in place (can_map_m2_direct). A contiguous transposed copy made the
            // host walk every element of every weight on first use -- the GGML copy of a
            // bare transpose is a single-threaded element loop -- and the native side then
            // packed that copy back into [out, in] on every call. For a Qwen-Image-2.1
            // edit that was 62 transposes and most of the reference-image encode: 4 s
            // under CoreCLR, 69 s in the Mac app, whose managed code runs on Mono.
            // Elsewhere the transposed copy stays: direct CUDA releases the original
            // once its transpose exists (see GetOrCreateTransposedWeight).
            using Tensor weightView = _useNativeAttention ? _weights[weightName].Transpose() : null;
            Tensor weightT = weightView ?? GetOrCreateTransposedWeight(weightName);
            int seqLen = (int)input.Sizes[0];
            int outDim = (int)weightT.Sizes[1];

            var result = new Tensor(_allocator, DType.Float32, seqLen, outDim);

            Tensor contiguousInput = input.IsContiguous() ? null : Ops.NewContiguous(input);
            Tensor src = contiguousInput ?? input;

            HalfOperandGemm.Addmm(result, 0, result, 1.0f, src, weightT);

            contiguousInput?.Dispose();

            if (_weights.TryGetValue(biasName, out var bias))
                Ops.Add(result, result, bias);

            return result;
        }

        // The pure-C# backend runs the packed linears, the vectorized GELU and the managed
        // attention; the other backends keep Ops.Addmm and the Ops-based attention.
        private bool UseCpuLinear => _cpuManaged;
        private bool UseCpuAttention => _cpuManaged;
        private readonly Dictionary<string, QwenImage.PackedPanels> _cpuPackedWeights = new();
        private readonly QwenImage.CpuAttentionWorkspace _cpuAttentionWorkspace = new();

        /// <summary>
        /// y[seq, out] = x[seq, in] W^T + b on the pure-C# backend: the packed SGEMM with W
        /// packed once per weight into NR-column panels (it replaces the transposed F32 copy
        /// the generic path keeps), x packed per call, and the bias folded into the tile init.
        /// A null <paramref name="weight"/> means the <c>_weights</c> entry <paramref name="key"/>,
        /// which is released once packed: nothing on this path reads it again, so the encoder
        /// holds one copy of its linear weights instead of two (the Qwen3-VL-8B F16 mmproj's
        /// are ~2.3 GB as F32). Such a pack then keeps the ISA it was made with.
        /// </summary>
        private unsafe Tensor CpuLinear(Tensor input, string key, Tensor weight, Tensor bias)
        {
            var isa = QwenImage.CpuPackedGemm.Isa;
            QwenImage.PackedPanels packed;
            // Locked: once the F32 source is released, a second encode that missed the cache
            // would find neither the pack nor the weight.
            lock (_cpuPackedWeights)
            {
                // A pack for another ISA (tests switch CpuPackedGemm.Isa) is redone only while its
                // F32 source still exists.
                if (!_cpuPackedWeights.TryGetValue(key, out packed) ||
                    (packed.Isa != isa && (weight != null || _weights.ContainsKey(key))))
                {
                    bool release = weight == null;
                    weight ??= _weights[key];
                    int n = (int)weight.Sizes[0], k = (int)weight.Sizes[1];
                    using (var contiguousWeight = weight.IsContiguous() ? null : Ops.NewContiguous(weight))
                        packed = QwenImage.CpuPackedGemm.PackB(GetFloatPtr(contiguousWeight ?? weight), k, n, 1, k, isa);
                    _cpuPackedWeights[key] = packed;
                    if (release)
                    {
                        _weights.Remove(key);
                        weight.Dispose();
                    }
                }
            }
            isa = packed.Isa;
            int outDim = packed.Rows, inDim = packed.K;
            int seqLen = (int)input.Sizes[0];
            if ((int)input.Sizes[1] != inDim)
                throw new ArgumentException($"linear {key}: input width {input.Sizes[1]} != weight width {inDim}");
            using var contiguousInput = input.IsContiguous() ? null : Ops.NewContiguous(input);
            var result = new Tensor(_allocator, DType.Float32, seqLen, outDim);
            var a = QwenImage.CpuPackedGemm.PackA(GetFloatPtr(contiguousInput ?? input), seqLen, inDim, inDim, 1, isa);
            float* biasPtr = bias != null && bias.ElementCount() == outDim ? GetFloatPtr(bias) : null;
            QwenImage.CpuPackedGemm.Gemm(a, new QwenImage.PrepackedPanelSource(packed), outDim, GetFloatPtr(result), outDim,
                biasN: biasPtr);
            if (bias != null && biasPtr == null)
                Ops.Add(result, result, bias);
            return result;
        }

        private Tensor LayerNormOp(Tensor input, string weightName, string biasName)
        {
            _weights.TryGetValue(biasName, out var bias);
            return Ops.LayerNorm(null, input, _weights[weightName], bias, _eps);
        }

        private static unsafe float* GetFloatPtr(Tensor t) =>
            TensorComputePrimitives.GetFloatPointer(t);

        /// <summary>
        /// Transpose a 2D weight through host memory and upload the result.
        /// NewContiguous over a transposed view has no CUDA kernel (the inner
        /// stride is not 1), so it lands in the CUDA CPU fallback, whose
        /// CopyLogical walks every element through the scalar
        /// Get/SetElementAsFloat accessors. Across the 27 blocks' QKV / out / FFN
        /// weights that is ~390M scalar round trips — 38 s of first-encode latency.
        /// </summary>
        private unsafe Tensor HostTranspose2D(Tensor weight)
        {
            int rows = (int)weight.Sizes[0];
            int cols = (int)weight.Sizes[1];
            float[] src = weight.GetElementsAsFloat(rows * cols);
            var transposed = new Tensor(_allocator, DType.Float32, cols, rows);
            using (var staging = new HostStaging(transposed, true))
            {
                float* dst = staging.Ptr;
                fixed (float* srcPtr = src)
                {
                    long srcPtrL = (long)srcPtr;
                    long dstPtrL = (long)dst;
                    Parallel.For(0, cols, c =>
                    {
                        float* s = (float*)srcPtrL;
                        float* d = (float*)dstPtrL + (long)c * rows;
                        for (int r = 0; r < rows; r++)
                            d[r] = s[(long)r * cols + c];
                    });
                }
            }

            return transposed;
        }

        private unsafe Tensor GetOrCreateTransposedWeight(string weightName)
        {
            if (_transposedWeights.TryGetValue(weightName, out var transposed))
                return transposed;

            Tensor weight = _weights[weightName];
            if (_cudaDirect && weight.DimensionCount == 2)
            {
                transposed = HostTranspose2D(weight);
                _transposedWeights[weightName] = transposed;
                // Release the untransposed original: nothing on this path reads it
                // again (LinearForwardWithBias takes its output dim from the
                // transpose, and the GGML fused block paths are gated off). The
                // 27 blocks' QKV / out / FFN weights are ~1.6 GB of F32, and
                // keeping both copies resident next to a multi-GB language model
                // is what pushes a 16 GB card into WDDM shared-memory spillover —
                // where the encoder's ~350 MB of per-block activations run 6x
                // slower and each successive image degrades further.
                _weights.Remove(weightName);
                weight.Dispose();
                return transposed;
            }

            using var weightViewT = weight.Transpose();
            transposed = Ops.NewContiguous(weightViewT);
            _transposedWeights[weightName] = transposed;
            return transposed;
        }

        private unsafe Tensor GetOrCreatePositionEmbedding(int gridH, int gridW)
        {
            long key = ((long)gridH << 32) | (uint)gridW;
            if (_positionEmbeddingCache.TryGetValue(key, out var cached))
                return cached;

            int numPatches = gridH * gridW;
            cached = new Tensor(_allocator, DType.Float32, numPatches, _hiddenSize);
            float* posPtr = GetFloatPtr(_weights["v.position_embd.weight"]);
            using var staging = new HostStaging(cached, _cudaDirect);
            float* dstPtr = staging.Ptr;

            float stepH = gridH > 1 ? (float)(_gridPerSide - 1) / (gridH - 1) : 0f;
            float stepW = gridW > 1 ? (float)(_gridPerSide - 1) / (gridW - 1) : 0f;
            int hiddenSize = _hiddenSize;
            int gridPerSide = _gridPerSide;
            int vLen = Vector<float>.Count;

            // Written in block order so the table lines up with the block-ordered
            // patch-embed rows (see GetOrCreateBlockOrder / PatchEmbed).
            int[] blockOrder = GetOrCreateBlockOrder(gridH, gridW);

            long posPtrL = (long)posPtr;
            long dstPtrL = (long)dstPtr;

            fixed (int* orderPtr = blockOrder)
            {
            long orderPtrL = (long)orderPtr;
            Parallel.For(0, gridH, brow =>
            {
                float* pos = (float*)posPtrL;
                float* dst = (float*)dstPtrL;
                int* order = (int*)orderPtrL;

                for (int bcol = 0; bcol < gridW; bcol++)
                {
                    int destIdx = brow * gridW + bcol;
                    int rasterIdx = order[destIdx];
                    int h = rasterIdx / gridW;
                    int w = rasterIdx - h * gridW;
                    float y = h * stepH;
                    float x = w * stepW;

                    int fy = (int)y;
                    int fx = (int)x;
                    int cy = Math.Min(fy + 1, gridPerSide - 1);
                    int cx = Math.Min(fx + 1, gridPerSide - 1);
                    float dy = y - fy;
                    float dx = x - fx;

                    float wt00 = (1 - dy) * (1 - dx);
                    float wt01 = (1 - dy) * dx;
                    float wt10 = dy * (1 - dx);
                    float wt11 = dy * dx;

                    int idx00 = fy * gridPerSide + fx;
                    int idx01 = fy * gridPerSide + cx;
                    int idx10 = cy * gridPerSide + fx;
                    int idx11 = cy * gridPerSide + cx;

                    float* dstRow = dst + (long)destIdx * hiddenSize;
                    float* p00 = pos + (long)idx00 * hiddenSize;
                    float* p01 = pos + (long)idx01 * hiddenSize;
                    float* p10 = pos + (long)idx10 * hiddenSize;
                    float* p11 = pos + (long)idx11 * hiddenSize;

                    var v00 = new Vector<float>(wt00);
                    var v01 = new Vector<float>(wt01);
                    var v10 = new Vector<float>(wt10);
                    var v11 = new Vector<float>(wt11);

                    int d = 0;
                    for (; d <= hiddenSize - vLen; d += vLen)
                    {
                        var a = TensorComputePrimitives.LoadVector(p00 + d);
                        var b = TensorComputePrimitives.LoadVector(p01 + d);
                        var c = TensorComputePrimitives.LoadVector(p10 + d);
                        var e = TensorComputePrimitives.LoadVector(p11 + d);
                        var r = a * v00 + b * v01 + c * v10 + e * v11;
                        TensorComputePrimitives.StoreVector(dstRow + d, r);
                    }
                    for (; d < hiddenSize; d++)
                        dstRow[d] = wt00 * p00[d] + wt01 * p01[d] + wt10 * p10[d] + wt11 * p11[d];
                }
            });
            }

            _positionEmbeddingCache[key] = cached;
            return cached;
        }

        private RopeCache GetOrCreateRopeCache(int gridH, int gridW, int numPatches, int halfDim)
        {
            long key = ((long)gridH << 32) | (uint)gridW;
            if (_ropeCache.TryGetValue(key, out var cache))
                return cache;

            int[] gridY = new int[numPatches];
            int[] gridX = new int[numPatches];
            int idx = 0;
            for (int bh = 0; bh < gridH; bh += _spatialMergeSize)
            {
                for (int bw = 0; bw < gridW; bw += _spatialMergeSize)
                {
                    for (int mh = 0; mh < _spatialMergeSize; mh++)
                    {
                        for (int mw = 0; mw < _spatialMergeSize; mw++)
                        {
                            gridY[idx] = bh + mh;
                            gridX[idx] = bw + mw;
                            idx++;
                        }
                    }
                }
            }

            int numBands = halfDim / 2;
            float[] cosTable = new float[numPatches * halfDim];
            float[] sinTable = new float[numPatches * halfDim];
            float[] invFreqs = new float[numBands];
            for (int j = 0; j < numBands; j++)
                invFreqs[j] = 1f / MathF.Pow(_ropeTheta, (2f * j) / halfDim);

            for (int p = 0; p < numPatches; p++)
            {
                int baseIdx = p * halfDim;
                for (int j = 0; j < numBands; j++)
                {
                    float angleY = gridY[p] * invFreqs[j];
                    float angleX = gridX[p] * invFreqs[j];

                    // Qwen3-VL vision M-RoPE uses a BLOCKED frequency layout: the
                    // first half of the rotary pairs (indices 0..numBands-1) encode
                    // the row (Y/H) position, the second half (numBands..halfDim-1)
                    // encode the column (X/W) position. This matches ggml's
                    // GGML_ROPE_TYPE_VISION (first sections[0] dims use p_t=row, the
                    // next use p_h=col) and HF/vLLM rot_pos_emb, where
                    // cos[pos_ids].flatten() concatenates the H-frequency block then
                    // the W-frequency block. An interleaved [Y0,X0,Y1,X1,...] layout
                    // rotates the wrong head dimensions and scrambles the spatial
                    // encoding (coarse gist survives, fine reading/OCR fails).
                    cosTable[baseIdx + j] = MathF.Cos(angleY);
                    sinTable[baseIdx + j] = MathF.Sin(angleY);
                    cosTable[baseIdx + numBands + j] = MathF.Cos(angleX);
                    sinTable[baseIdx + numBands + j] = MathF.Sin(angleX);
                }
            }

            int[] positions = new int[4 * numPatches];
            for (int p = 0; p < numPatches; p++)
            {
                positions[p] = positions[2 * numPatches + p] = gridY[p];
                positions[numPatches + p] = positions[3 * numPatches + p] = gridX[p];
            }

            cache = new RopeCache { CosTable = cosTable, SinTable = sinTable, Positions = positions };
            _ropeCache[key] = cache;
            return cache;
        }

        public void Dispose()
        {
            // The GGML ops' copies go first: a copy that outlived its host bytes would serve the next tensor at that address.
            ReleaseDeviceCopies();
            foreach (var w in _f16Linears.Values)
                w.Dispose();
            _f16Linears.Clear();
            foreach (var w in _positionEmbeddingCache.Values)
                w.Dispose();
            _positionEmbeddingCache.Clear();
            foreach (var w in _transposedWeights.Values)
                w.Dispose();
            _transposedWeights.Clear();
            foreach (var w in _weights.Values)
                w.Dispose();
            _weights.Clear();
            foreach (var (cos, sin) in _ropeDeviceCache.Values)
            {
                cos.Dispose();
                sin.Dispose();
            }
            _ropeDeviceCache.Clear();
            _ropeCache.Clear();
            _blockOrderCache.Clear();
            _cpuPackedWeights.Clear();
            _cpuAttentionWorkspace.K = _cpuAttentionWorkspace.Vt = Array.Empty<QwenImage.PackedPanels>();
        }
    }
}
