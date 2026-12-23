using System;
using TensorSharp.Core;

namespace TensorSharp.MLX
{
    public static class MlxFusedOps
    {
        // The packed multi-row GatedDeltaNet kernels run every Qwen 3.5-family GDN
        // layer on MLX, prefill included, whatever the prompt length.
        //
        // They have to, because the UNPACKED prefill path leaves an
        // incorrect recurrent state behind on MLX. The giveaway is that prefill
        // itself looks fine - Qwen3.5-9B's prefill logits match ggml_metal to 4
        // decimal places - but the FIRST decode token after a >=64-token prompt is
        // wrong (argmax 8160 vs 248068), because in a GatedDeltaNet the context
        // lives in the recurrent state rather than a KV cache. Downstream that
        // reads as "the model answered a question it was never asked".
        //
        // Verified with the packed kernel on: Qwen3.5-9B decode0 becomes 248068,
        // matching ggml_metal exactly, and Qwen3.6-27B / Qwen3.6-35B-A3B are
        // bit-for-bit unchanged (they were already correct), so this is a strict
        // improvement rather than a trade between models. A minimum prompt length
        // for the packed kernel once let the unpacked prefill run below it, and
        // Qwen3.5-9B then produced the exact same decode trace for two completely
        // different short prompts (271/8160/369/264): the recurrent state it
        // carried out of prefill did not depend on the prompt at all.

        // Device-side MoE router top-K + (normalized) softmax. Writes
        //   topIndices[K] = indices of the K largest logits along axis -1
        //   routeWeights[1, K] = softmax(top-K logits) — normalized within
        //                          the K selected experts
        // Used by Qwen3.5 MoE decode to skip the per-MoE-layer host sync
        // on routerLogits. Eliminates ~60 GetFloatPtr round trips per
        // decode token (Qwen3.6-35B-A3B has 60 MoE layers).
        //
        // Requires: routerLogits shape [1, numExperts], topIndices [K]
        // int32, routeWeights [1, K] float32, all MLX-backed.
        public static bool TryMoeRouterTopKSoftmax(
            Tensor routerLogits,
            Tensor topIndices,
            Tensor routeWeights)
        {
            // routerLogits [R, E]; topIndices [R * K] (row r's K at r * K, in no particular order); routeWeights [R, K] in the
            // same order: each row's top K logits, softmaxed over those K (the renormalized softmax of the K).
            if (routerLogits == null || topIndices == null || routeWeights == null)
                return false;
            if (routerLogits.Storage is not MlxStorage
                || topIndices.Storage is not MlxStorage
                || routeWeights.Storage is not MlxStorage)
                return false;
            if (routerLogits.ElementType != DType.Float32
                || topIndices.ElementType != DType.Int32
                || routeWeights.ElementType != DType.Float32)
                return false;
            if (routerLogits.DimensionCount != 2 || routeWeights.DimensionCount != 2)
                return false;
            int rows = checked((int)routerLogits.Sizes[0]);
            int numExperts = checked((int)routerLogits.Sizes[1]);
            int K = checked((int)routeWeights.Sizes[1]);
            if (rows <= 0 || K <= 0 || K >= numExperts || routeWeights.Sizes[0] != rows || topIndices.ElementCount() != (long)rows * K)
                return false;

            return MlxWorker.Shared.Invoke(() =>
            {
                MlxNative.MlxArray logitsView = default;
                MlxNative.MlxArray neg = default;
                MlxNative.MlxArray partIdx = default;
                MlxNative.MlxArray topIdx2d = default;
                MlxNative.MlxArray topIdxInt = default;
                MlxNative.MlxArray topIdxFlat = default;
                MlxNative.MlxArray topLogits = default;
                MlxNative.MlxArray softmaxed = default;
                try
                {
                    logitsView = GetView(routerLogits);
                    // Negate so argpartition's "k smallest" gives top-K largest.
                    neg = MlxNative.Unary(MlxNative.MlxUnaryOp.Neg, logitsView);
                    // [R, numExperts] uint32 — each row's first K positions are its top-K largest.
                    partIdx = MlxNative.ArgPartitionAxis(neg, K - 1, axis: 1);
                    topIdx2d = MlxNative.Slice(
                        partIdx,
                        starts: new[] { 0, 0 },
                        stops: new[] { rows, K },
                        strides: new[] { 1, 1 });
                    // Cast uint32 → int32 (the batched kernels expect int32 indices).
                    topIdxInt = MlxNative.Astype(topIdx2d, DType.Int32);
                    // Gather each row's top-K logits and softmax them (normalized within the K selected experts — matches
                    // the Qwen3.5 _normTopKProb host-side semantics).
                    topLogits = MlxNative.TakeAlongAxis(logitsView, topIdxInt, axis: 1);
                    softmaxed = MlxNative.SoftmaxLastAxis(topLogits);
                    topIdxFlat = MlxNative.Reshape(topIdxInt, new[] { rows * K });

                    SetDeviceResult(topIndices, topIdxFlat);
                    topIdxFlat = default;
                    SetDeviceResult(routeWeights, softmaxed);
                    softmaxed = default;
                    return true;
                }
                catch
                {
                    return false;
                }
                finally
                {
                    MlxNative.FreeArray(logitsView);
                    MlxNative.FreeArray(neg);
                    MlxNative.FreeArray(partIdx);
                    MlxNative.FreeArray(topIdx2d);
                    MlxNative.FreeArray(topIdxInt);
                    MlxNative.FreeArray(topIdxFlat);
                    MlxNative.FreeArray(topLogits);
                    MlxNative.FreeArray(softmaxed);
                }
            });
        }

        // Async variant: schedules graph execution on Metal and returns
        // immediately. The next host read drains the queue. Use this at
        // layer boundaries so Metal command-buffer issue overlaps with
        // completion of earlier layers — mirrors ollama mlxrunner's
        // mlx.AsyncEval at each forward step.
        public static bool TryAsyncEvaluate(Tensor tensor)
        {
            if (tensor == null || tensor.Storage is not MlxStorage)
                return false;

            MlxNative.MlxArray view = default;
            try
            {
                view = GetView(tensor);
                MlxNative.AsyncEval(view);
                return true;
            }
            catch
            {
                return false;
            }
            finally
            {
                MlxNative.FreeArray(view);
            }
        }

        /// <summary>
        /// Fused (residual += input; normedOut = RmsNorm(updated residual, normWeight)).
        /// On success, <paramref name="residual"/> is updated in place to
        /// (residual + input) and <paramref name="normedOut"/> is filled with
        /// RmsNorm of the updated residual using <paramref name="normWeight"/>.
        /// Saves one MLX dispatch vs the equivalent Ops.Add + Ops.RMSNorm pair
        /// in the pre-norm transformer block pattern.
        /// </summary>
        public static bool TryAddRmsNorm(Tensor residual, Tensor input, Tensor normWeight, float eps, Tensor normedOut)
        {
            if (!CanUseResult(residual)
                || !CanUseResult(input)
                || !CanUseResult(normWeight)
                || !CanUseResult(normedOut)
                || residual.DimensionCount != 2
                || input.DimensionCount != 2
                || normWeight.DimensionCount != 1
                || normedOut.DimensionCount != 2
                || residual.Sizes[0] != input.Sizes[0]
                || residual.Sizes[1] != input.Sizes[1]
                || residual.Sizes[0] != normedOut.Sizes[0]
                || residual.Sizes[1] != normedOut.Sizes[1]
                || normWeight.Sizes[0] != residual.Sizes[1])
            {
                return false;
            }

            int rows = checked((int)residual.Sizes[0]);
            int hiddenDim = checked((int)residual.Sizes[1]);
            return MlxWorker.Shared.Invoke(() =>
            {
                MlxNative.MlxArray residualView = default;
                MlxNative.MlxArray inputView = default;
                MlxNative.MlxArray weightView = default;
                MlxNative.MlxArray updated = default;
                MlxNative.MlxArray normed = default;
                try
                {
                    residualView = GetView(residual);
                    inputView = GetView(input);
                    weightView = GetView(normWeight);
                    (updated, normed) = MlxNative.AddRmsNorm(residualView, inputView, weightView, eps, rows, hiddenDim);
                    SetDeviceResult(residual, updated);
                    updated = default;
                    SetDeviceResult(normedOut, normed);
                    normed = default;
                    return true;
                }
                catch
                {
                    return false;
                }
                finally
                {
                    MlxNative.FreeArray(residualView);
                    MlxNative.FreeArray(inputView);
                    MlxNative.FreeArray(weightView);
                    MlxNative.FreeArray(updated);
                    MlxNative.FreeArray(normed);
                }
            });
        }

        public static bool TryRmsNormAddInPlace(Tensor residual, Tensor input, Tensor normWeight, float eps)
        {
            if (!CanUseResult(residual)
                || !CanUseResult(input)
                || !CanUseResult(normWeight)
                || residual.DimensionCount != 2
                || input.DimensionCount != 2
                || normWeight.DimensionCount != 1
                || residual.Sizes[0] != input.Sizes[0]
                || residual.Sizes[1] != input.Sizes[1]
                || normWeight.Sizes[0] != residual.Sizes[1])
            {
                return false;
            }

            int rows = checked((int)residual.Sizes[0]);
            int hiddenDim = checked((int)residual.Sizes[1]);
            return MlxWorker.Shared.Invoke(() =>
            {
                MlxNative.MlxArray residualView = default;
                MlxNative.MlxArray inputView = default;
                MlxNative.MlxArray weightView = default;
                MlxNative.MlxArray output = default;
                try
                {
                    residualView = GetView(residual);
                    inputView = GetView(input);
                    weightView = GetView(normWeight);
                    output = MlxNative.RmsNormAdd(residualView, inputView, weightView, eps, rows, hiddenDim);
                    SetDeviceResult(residual, output);
                    output = default;
                    return true;
                }
                catch
                {
                    return false;
                }
                finally
                {
                    MlxNative.FreeArray(residualView);
                    MlxNative.FreeArray(inputView);
                    MlxNative.FreeArray(weightView);
                    MlxNative.FreeArray(output);
                }
            });
        }

        public static bool TryGeluMulSplit(Tensor result, Tensor gateUp, int halfDim)
        {
            if (!CanUseResult(result)
                || !CanUseResult(gateUp)
                || gateUp.DimensionCount != 2
                || result.DimensionCount != 2
                || halfDim <= 0
                || gateUp.Sizes[1] != 2L * halfDim
                || result.Sizes[0] != gateUp.Sizes[0]
                || result.Sizes[1] != halfDim)
            {
                return false;
            }

            int rows = checked((int)gateUp.Sizes[0]);
            MlxNative.MlxArray gateUpView = default;
            MlxNative.MlxArray output = default;
            try
            {
                gateUpView = GetView(gateUp);
                output = MlxNative.GeluMulSplit(gateUpView, rows, halfDim);
                SetDeviceResult(result, output);
                output = default;
                return true;
            }
            catch
            {
                return false;
            }
            finally
            {
                MlxNative.FreeArray(gateUpView);
                MlxNative.FreeArray(output);
            }
        }

        /// <summary>
        /// Update <c>cache[:, startPos : startPos + seqLen, :] = src</c> in a
        /// single MLX <c>slice_update</c> dispatch. Replaces the per-head
        /// <c>Ops.Copy(cacheHead.Narrow(...), srcHead)</c> loop in
        /// <c>ModelBase.TryCopyHeadFirstToCacheMlx</c>, which costs
        /// <c>kvHeads × (AsStrided + Contiguous + Reshape + SliceUpdate) = 8+
        /// MLX ops per KV-cache write per layer</c>. Decode dispatches this
        /// for K and V on every layer (84 ops/token × 42 layers = ~3.5K
        /// dispatches saved per token at typical Gemma 4 dims).
        ///
        /// <paramref name="cache"/> must be a 3D MLX-backed float tensor
        /// <c>[heads, cacheLen, headDim]</c> that owns its storage (no
        /// offset/strided view). <paramref name="src"/> must be a 3D
        /// MLX-backed float tensor <c>[heads, seqLen, headDim]</c>.
        /// </summary>
        public static bool TryWriteKvCacheBlock(Tensor cache, Tensor src, int startPos, int seqLen)
        {
            if (cache == null || src == null)
                return false;
            if (cache.Storage is not MlxStorage cacheStorage || src.Storage is not MlxStorage)
                return false;
            if (cache.ElementType != DType.Float32 && cache.ElementType != DType.Float16)
                return false;
            if (src.ElementType != DType.Float32 && src.ElementType != DType.Float16)
                return false;
            if (cache.DimensionCount != 3 || src.DimensionCount != 3)
                return false;
            if (cache.Sizes[0] != src.Sizes[0] || cache.Sizes[2] != src.Sizes[2])
                return false;
            if (src.Sizes[1] != seqLen)
                return false;
            if (startPos < 0 || (long)startPos + seqLen > cache.Sizes[1])
                return false;
            // Storage must own the whole cache so we can ReplaceDeviceArray
            // with the slice_update result. Sub-views aren't supported here
            // (the caller would have to plumb its own bookkeeping for that
            // case, and KV caches don't use sub-views in practice).
            if (cache.StorageOffset != 0 || cache.Storage.ElementCount != cache.ElementCount())
                return false;

            int heads = (int)cache.Sizes[0];
            int headDim = (int)cache.Sizes[2];

            return MlxWorker.Shared.Invoke(() =>
            {
                MlxNative.MlxArray cacheView = default;
                MlxNative.MlxArray srcView = default;
                MlxNative.MlxArray casted = default;
                MlxNative.MlxArray updated = default;
                try
                {
                    cacheView = GetView(cache);
                    srcView = GetView(src);
                    MlxNative.MlxArray slice = srcView;
                    if (src.ElementType != cache.ElementType)
                    {
                        casted = MlxNative.Astype(srcView, cache.ElementType);
                        slice = casted;
                    }
                    int[] starts = { 0, startPos, 0 };
                    int[] stops = { heads, startPos + seqLen, headDim };
                    int[] strides = { 1, 1, 1 };
                    updated = MlxNative.SliceUpdateMulti(cacheView, slice, starts, stops, strides);
                    cacheStorage.ReplaceDeviceArray(updated);
                    updated = default;
                    return true;
                }
                catch
                {
                    return false;
                }
                finally
                {
                    MlxNative.FreeArray(cacheView);
                    MlxNative.FreeArray(srcView);
                    MlxNative.FreeArray(casted);
                    MlxNative.FreeArray(updated);
                }
            });
        }

        public static bool TryFlatToHeadFirst(Tensor result, Tensor input, int numHeads, int seqLen, int headDim, int colOffset = 0)
        {
            if (!CanUseResult(result)
                || !CanUseResult(input)
                || input.DimensionCount != 2
                || result.DimensionCount != 3
                || numHeads <= 0
                || seqLen <= 0
                || headDim <= 0
                || colOffset < 0
                || input.Sizes[0] != seqLen
                || input.Sizes[1] > int.MaxValue
                || colOffset + (long)numHeads * headDim > input.Sizes[1]
                || result.Sizes[0] != numHeads
                || result.Sizes[1] != seqLen
                || result.Sizes[2] != headDim)
            {
                return false;
            }

            int sourceStride = checked((int)input.Sizes[1]);
            return MlxWorker.Shared.Invoke(() =>
            {
                MlxNative.MlxArray inputView = default;
                MlxNative.MlxArray output = default;
                try
                {
                    inputView = GetView(input);
                    output = MlxNative.FlatToHeadFirst(inputView, seqLen, numHeads, headDim, sourceStride, colOffset);
                    SetDeviceResult(result, output);
                    output = default;
                    return true;
                }
                catch
                {
                    return false;
                }
                finally
                {
                    MlxNative.FreeArray(inputView);
                    MlxNative.FreeArray(output);
                }
            });
        }

        public static bool TryNeoXRoPEFlatInPlace(Tensor data, Tensor cosTable, Tensor sinTable,
            int numHeads, int seqLen, int headDim, int rotHalf)
        {
            if (!CanUseResult(data)
                || !CanUseResult(cosTable)
                || !CanUseResult(sinTable)
                || data.DimensionCount != 2
                || cosTable.DimensionCount != 1
                || sinTable.DimensionCount != 1
                || numHeads <= 0
                || seqLen <= 0
                || headDim <= 0
                || rotHalf <= 0
                || rotHalf * 2 > headDim
                || data.Sizes[0] != seqLen
                || data.Sizes[1] != (long)numHeads * headDim
                || cosTable.Sizes[0] != (long)seqLen * rotHalf
                || sinTable.Sizes[0] != (long)seqLen * rotHalf)
            {
                return false;
            }

            return TryNeoXRoPEInPlace(data, cosTable, sinTable, numHeads, seqLen, headDim, rotHalf, headFirst: false);
        }

        public static bool TryNeoXRoPEHeadFirstInPlace(Tensor data, Tensor cosTable, Tensor sinTable,
            int numHeads, int seqLen, int headDim, int rotHalf)
        {
            if (!CanUseResult(data)
                || !CanUseResult(cosTable)
                || !CanUseResult(sinTable)
                || data.DimensionCount != 3
                || cosTable.DimensionCount != 1
                || sinTable.DimensionCount != 1
                || numHeads <= 0
                || seqLen <= 0
                || headDim <= 0
                || rotHalf <= 0
                || rotHalf * 2 > headDim
                || data.Sizes[0] != numHeads
                || data.Sizes[1] != seqLen
                || data.Sizes[2] != headDim
                || cosTable.Sizes[0] != (long)seqLen * rotHalf
                || sinTable.Sizes[0] != (long)seqLen * rotHalf)
            {
                return false;
            }

            return TryNeoXRoPEInPlace(data, cosTable, sinTable, numHeads, seqLen, headDim, rotHalf, headFirst: true);
        }

        private static bool TryNeoXRoPEInPlace(Tensor data, Tensor cosTable, Tensor sinTable,
            int numHeads, int seqLen, int headDim, int rotHalf, bool headFirst)
        {
            return MlxWorker.Shared.Invoke(() =>
            {
                MlxNative.MlxArray dataView = default;
                MlxNative.MlxArray cosView = default;
                MlxNative.MlxArray sinView = default;
                MlxNative.MlxArray output = default;
                try
                {
                    dataView = GetView(data);
                    cosView = GetView(cosTable);
                    sinView = GetView(sinTable);
                    output = MlxNative.NeoXRoPE(dataView, cosView, sinView, numHeads, seqLen, headDim, rotHalf, headFirst);
                    SetDeviceResult(data, output);
                    output = default;
                    return true;
                }
                catch
                {
                    return false;
                }
                finally
                {
                    MlxNative.FreeArray(dataView);
                    MlxNative.FreeArray(cosView);
                    MlxNative.FreeArray(sinView);
                    MlxNative.FreeArray(output);
                }
            });
        }


        /// <summary>
        /// Attention for <paramref name="seqLen"/> new query rows over a head-first
        /// [kvHeads, capacity, headDim] K/V cache whose rows [0, kvLen) the caller has
        /// already written — the new rows last. This is the call mlx-lm makes
        /// (KVCache.update_and_fetch, then mx.fast.scaled_dot_product_attention), and
        /// it serves decode and every prefill chunk alike.
        ///
        /// The cache is read through a strided view of its storage, in its own dtype:
        /// nothing narrows and copies the live prefix, up-casts the whole cache to F32,
        /// or keeps a second copy of K/V that snapshots of the model's cache would
        /// miss. The query is cast to the cache's dtype, so an F16 cache runs the
        /// half-precision kernels; scores still accumulate in F32 inside them.
        /// </summary>
        /// <param name="query">[seqLen, numHeads * headDim], F32, contiguous.</param>
        /// <param name="result">[seqLen, numHeads * headDim], F32, contiguous.</param>
        public static bool TryCachedAttention(
            Tensor result,
            Tensor query,
            Tensor kCache,
            Tensor vCache,
            int numHeads,
            int numKVHeads,
            int headDim,
            int seqLen,
            int kvLen,
            float scale,
            Tensor sinks = null,
            int slidingWindow = 0,
            int kvFloor = 0)
        {
            if (seqLen <= 0 || kvLen < seqLen || numHeads <= 0 || numKVHeads <= 0
                || numHeads % numKVHeads != 0 || headDim <= 0 || slidingWindow < 0
                || kvFloor < 0 || kvFloor > kvLen - seqLen)
                return false;
            if (sinks != null && (sinks.ElementType != DType.Float32
                || sinks.ElementCount() != numHeads || !(sinks.Storage is MlxStorage)))
                return false;
            if (!CanUseResult(result) || !CanUseResult(query)
                || result.ElementCount() != (long)seqLen * numHeads * headDim
                || query.ElementCount() != (long)seqLen * numHeads * headDim)
                return false;
            if (!IsWholeHeadFirstCache(kCache, numKVHeads, headDim, kvLen)
                || !IsWholeHeadFirstCache(vCache, numKVHeads, headDim, kvLen)
                || kCache.ElementType != vCache.ElementType
                || kCache.Sizes[1] != vCache.Sizes[1])
                return false;

            DType cacheType = kCache.ElementType;
            int capacity = (int)kCache.Sizes[1];

            // A sliding window only ever reaches back slidingWindow - 1 rows from the
            // chunk's first query, so the keys before that are left out of the view.
            // Within it, "causal" is still exact unless a later query of the chunk has
            // a window that starts past the view's first key; only then is an explicit
            // [seqLen, keys] mask needed.
            int firstPos = kvLen - seqLen;
            // Keys below kvFloor are not attended (a draft layer that resumed after a gap).
            int kvStart = Math.Max(kvFloor, slidingWindow > 0 ? Math.Max(0, firstPos - slidingWindow + 1) : 0);
            int keyCount = kvLen - kvStart;
            bool windowMask = slidingWindow > 0 && seqLen > 1 && kvLen - slidingWindow > kvStart;

            int[] cacheShape = { 1, numKVHeads, keyCount, headDim };
            long[] cacheStrides = { (long)numKVHeads * capacity * headDim, (long)capacity * headDim, headDim, 1 };
            long cacheOffset = (long)kvStart * headDim;

            return MlxWorker.Shared.Invoke(() =>
            {
                MlxNative.MlxArray qFlat = default;
                MlxNative.MlxArray qRows = default;
                MlxNative.MlxArray qHeads = default;
                MlxNative.MlxArray qTyped = default;
                MlxNative.MlxArray k = default;
                MlxNative.MlxArray v = default;
                MlxNative.MlxArray sinksView = default;
                MlxNative.MlxArray sinksTyped = default;
                MlxNative.MlxArray attention = default;
                MlxNative.MlxArray rowsFirst = default;
                MlxNative.MlxArray rowsTyped = default;
                MlxNative.MlxArray flat = default;
                try
                {
                    qFlat = GetView(query);
                    qRows = MlxNative.Reshape(qFlat, new[] { 1, seqLen, numHeads, headDim });
                    qHeads = MlxNative.Transpose(qRows, new[] { 0, 2, 1, 3 });
                    MlxNative.MlxArray q = qHeads;
                    if (cacheType != DType.Float32)
                    {
                        qTyped = MlxNative.Astype(qHeads, cacheType);
                        q = qTyped;
                    }
                    k = ((MlxStorage)kCache.Storage).CreateArrayView(cacheShape, cacheStrides, cacheOffset);
                    v = ((MlxStorage)vCache.Storage).CreateArrayView(cacheShape, cacheStrides, cacheOffset);
                    if (sinks != null)
                    {
                        // SDPA wants sinks that promote to the query dtype, so an F16
                        // cache takes F16 sinks.
                        sinksView = GetView(sinks);
                        sinksTyped = cacheType != DType.Float32
                            ? MlxNative.Astype(sinksView, cacheType)
                            : sinksView;
                    }

                    // "causal" is aligned to the LAST key, so a chunk that starts at
                    // kvLen - seqLen sees every earlier row and its own lower triangle.
                    attention = windowMask
                        ? MlxNative.FastScaledDotProductAttention(
                            q, k, v, scale, string.Empty,
                            SlidingWindowMask(firstPos, seqLen, kvStart, kvLen, slidingWindow),
                            sinks: sinksTyped)
                        : MlxNative.FastScaledDotProductAttention(
                            q, k, v, scale, seqLen == 1 ? string.Empty : "causal", default,
                            sinks: sinksTyped);
                    rowsFirst = MlxNative.Transpose(attention, new[] { 0, 2, 1, 3 });
                    // The cast (or, in F32, the explicit copy) lays the rows out
                    // contiguously, so the reshape below is metadata only.
                    rowsTyped = cacheType != DType.Float32
                        ? MlxNative.Astype(rowsFirst, DType.Float32)
                        : MlxNative.Contiguous(rowsFirst);
                    flat = MlxNative.Reshape(rowsTyped, new[] { seqLen, numHeads * headDim });
                    SetDeviceResult(result, flat);
                    flat = default;
                    return true;
                }
                catch
                {
                    return false;
                }
                finally
                {
                    MlxNative.FreeArray(qFlat);
                    MlxNative.FreeArray(qRows);
                    MlxNative.FreeArray(qHeads);
                    MlxNative.FreeArray(qTyped);
                    MlxNative.FreeArray(k);
                    MlxNative.FreeArray(v);
                    if (sinksTyped.Ctx != sinksView.Ctx)
                        MlxNative.FreeArray(sinksTyped);
                    MlxNative.FreeArray(sinksView);
                    MlxNative.FreeArray(attention);
                    MlxNative.FreeArray(rowsFirst);
                    MlxNative.FreeArray(rowsTyped);
                    MlxNative.FreeArray(flat);
                }
            });
        }

        // Every sliding-window layer of one forward shares the same mask, so the last
        // one built is kept (only ever touched on the MLX worker thread).
        private static (int FirstPos, int SeqLen, int KvStart, int KvLen, int Window) _windowMaskKey;
        private static MlxNative.MlxArray _windowMask;

        /// <summary>
        /// Boolean [seqLen, kvLen - kvStart] mask: query row i (absolute position
        /// firstPos + i) keeps key column j (absolute position kvStart + j) when
        /// 0 &lt;= (firstPos + i) - (kvStart + j) &lt; window. The caller borrows it.
        /// </summary>
        private static MlxNative.MlxArray SlidingWindowMask(int firstPos, int seqLen, int kvStart, int kvLen, int window)
        {
            var key = (firstPos, seqLen, kvStart, kvLen, window);
            if (_windowMask.IsValid && _windowMaskKey == key)
                return _windowMask;

            MlxNative.MlxArray rows = default, rowsColumn = default, cols = default, colsRow = default;
            MlxNative.MlxArray distance = default, minusOne = default, width = default;
            MlxNative.MlxArray notFuture = default, inWindow = default;
            try
            {
                rows = MlxNative.Arange(firstPos, firstPos + seqLen, 1, DType.Int32);
                rowsColumn = MlxNative.Reshape(rows, new[] { seqLen, 1 });
                cols = MlxNative.Arange(kvStart, kvLen, 1, DType.Int32);
                colsRow = MlxNative.Reshape(cols, new[] { 1, kvLen - kvStart });
                distance = MlxNative.Binary(MlxNative.MlxBinaryOp.Sub, rowsColumn, colsRow);
                minusOne = MlxNative.NewScalar(-1);
                width = MlxNative.NewScalar(window);
                notFuture = MlxNative.Greater(distance, minusOne);
                inWindow = MlxNative.Greater(width, distance);
                MlxNative.MlxArray mask = MlxNative.Where(notFuture, inWindow, notFuture);

                MlxNative.FreeArray(_windowMask);
                _windowMask = mask;
                _windowMaskKey = key;
                return mask;
            }
            finally
            {
                MlxNative.FreeArray(rows);
                MlxNative.FreeArray(rowsColumn);
                MlxNative.FreeArray(cols);
                MlxNative.FreeArray(colsRow);
                MlxNative.FreeArray(distance);
                MlxNative.FreeArray(minusOne);
                MlxNative.FreeArray(width);
                MlxNative.FreeArray(notFuture);
                MlxNative.FreeArray(inWindow);
            }
        }

        private static bool IsWholeHeadFirstCache(Tensor cache, int numKVHeads, int headDim, int kvLen)
        {
            return cache != null
                && cache.Storage is MlxStorage
                && (cache.ElementType == DType.Float16 || cache.ElementType == DType.Float32)
                && cache.DimensionCount == 3
                && cache.Sizes[0] == numKVHeads
                && cache.Sizes[2] == headDim
                && cache.Sizes[1] >= kvLen
                && cache.StorageOffset == 0
                && cache.IsContiguous()
                && cache.Storage.ElementCount == cache.ElementCount();
        }

        public static bool TryDecodeAttention(
            Tensor result,
            Tensor qFlat,
            Tensor kCache,
            Tensor vCache,
            int numHeads,
            int numKVHeads,
            int headDim,
            int attendStart,
            int attendLen,
            int cacheLen,
            bool circular,
            float scale)
        {
            if (attendLen <= 0 || attendStart < 0 || cacheLen <= 0)
                return false;
            if (!CanUseAttentionTensor(qFlat) || !CanUseAttentionTensor(kCache) || !CanUseAttentionTensor(vCache))
                return false;
            if (qFlat.ElementCount() != (long)numHeads * headDim)
                return false;

            // Batch the entire decode-attention sub-graph (narrows + view +
            // TryRunHeadFirstAttention, which itself issues several MLX
            // ops) into one worker round-trip. Without this wrapper each
            // attention layer at decode pays ~15+ queue hand-offs.
            return MlxWorker.Shared.Invoke(() =>
            {
                Tensor kLogical = null;
                Tensor vLogical = null;
                try
                {
                    if (circular)
                    {
                        int firstSlot = attendStart % cacheLen;
                        if (firstSlot < 0)
                            firstSlot += cacheLen;

                        if (TryCircularDecodeAttention(result, qFlat, kCache, vCache,
                            numHeads, numKVHeads, headDim, firstSlot, attendLen, cacheLen, scale))
                        {
                            return true;
                        }

                        if (firstSlot + attendLen <= cacheLen)
                        {
                            kLogical = kCache.Narrow(1, firstSlot, attendLen);
                            vLogical = vCache.Narrow(1, firstSlot, attendLen);
                        }
                        else
                        {
                            int tailLen = cacheLen - firstSlot;
                            int headLen = attendLen - tailLen;
                            using var kTail = kCache.Narrow(1, firstSlot, tailLen);
                            using var kHead = kCache.Narrow(1, 0, headLen);
                            using var vTail = vCache.Narrow(1, firstSlot, tailLen);
                            using var vHead = vCache.Narrow(1, 0, headLen);
                            kLogical = Ops.Concat(null, 1, kTail, kHead);
                            vLogical = Ops.Concat(null, 1, vTail, vHead);
                        }
                    }
                    else
                    {
                        if (attendStart + attendLen > cacheLen)
                            return false;

                        kLogical = kCache.Narrow(1, attendStart, attendLen);
                        vLogical = vCache.Narrow(1, attendStart, attendLen);
                    }

                    using var qHeads = qFlat.View(numHeads, 1, headDim);
                    return TryRunHeadFirstAttention(result, qHeads, kLogical, vLogical,
                        numHeads, numKVHeads, 1, attendLen, headDim, string.Empty, scale);
                }
                finally
                {
                    kLogical?.Dispose();
                    vLogical?.Dispose();
                }
            });
        }

        private static bool TryCircularDecodeAttention(
            Tensor result,
            Tensor qFlat,
            Tensor kCache,
            Tensor vCache,
            int numHeads,
            int numKVHeads,
            int headDim,
            int firstSlot,
            int attendLen,
            int cacheLen,
            float scale)
        {
            if (!CanUseResult(result)
                || !CanUseAttentionTensor(qFlat)
                || !CanUseAttentionTensor(kCache)
                || !CanUseAttentionTensor(vCache)
                || qFlat.ElementType != DType.Float32
                || !qFlat.IsContiguous()
                || !kCache.IsContiguous()
                || !vCache.IsContiguous()
                || headDim <= 0
                || headDim > 256
                || attendLen <= 0
                || attendLen > cacheLen
                || numHeads <= 0
                || numKVHeads <= 0
                || numHeads % numKVHeads != 0
                || result.DimensionCount != 2
                || result.Sizes[0] != 1
                || result.Sizes[1] != (long)numHeads * headDim
                || qFlat.ElementCount() != (long)numHeads * headDim
                || kCache.DimensionCount != 3
                || vCache.DimensionCount != 3
                || kCache.Sizes[0] != numKVHeads
                || vCache.Sizes[0] != numKVHeads
                || kCache.Sizes[1] != cacheLen
                || vCache.Sizes[1] != cacheLen
                || kCache.Sizes[2] != headDim
                || vCache.Sizes[2] != headDim)
            {
                return false;
            }

            return MlxWorker.Shared.Invoke(() =>
            {
                MlxNative.MlxArray qView = default;
                MlxNative.MlxArray kView = default;
                MlxNative.MlxArray vView = default;
                MlxNative.MlxArray output = default;
                try
                {
                    qView = GetView(qFlat);
                    kView = GetView(kCache);
                    vView = GetView(vCache);
                    output = MlxNative.CircularDecodeAttention(
                        qView,
                        kView,
                        vView,
                        numHeads,
                        numKVHeads,
                        headDim,
                        cacheLen,
                        firstSlot,
                        attendLen,
                        scale);
                    SetDeviceResult(result, output);
                    output = default;
                    return true;
                }
                catch
                {
                    return false;
                }
                finally
                {
                    MlxNative.FreeArray(qView);
                    MlxNative.FreeArray(kView);
                    MlxNative.FreeArray(vView);
                    MlxNative.FreeArray(output);
                }
            });
        }

        private static bool TryRunHeadFirstAttention(
            Tensor result,
            Tensor qHeads,
            Tensor kHeads,
            Tensor vHeads,
            int numHeads,
            int numKVHeads,
            int seqLen,
            int kvLen,
            int headDim,
            string maskMode,
            float scale)
        {
            if (!CanUseFastAttention(numHeads, numKVHeads, seqLen, kvLen, headDim))
                return false;

            if (!CanUseResult(result)
                || !CanUseAttentionTensor(qHeads)
                || !CanUseAttentionTensor(kHeads)
                || !CanUseAttentionTensor(vHeads)
                || qHeads.ElementType != DType.Float32
                || result.Sizes.Length != 2
                || result.Sizes[0] != seqLen
                || result.Sizes[1] != (long)numHeads * headDim
                || qHeads.Sizes.Length != 3
                || kHeads.Sizes.Length != 3
                || vHeads.Sizes.Length != 3
                || qHeads.Sizes[0] != numHeads
                || qHeads.Sizes[1] != seqLen
                || qHeads.Sizes[2] != headDim
                || kHeads.Sizes[0] != numKVHeads
                || kHeads.Sizes[1] != kvLen
                || kHeads.Sizes[2] != headDim
                || vHeads.Sizes[0] != numKVHeads
                || vHeads.Sizes[1] != kvLen
                || vHeads.Sizes[2] != headDim)
            {
                return false;
            }

            return MlxWorker.Shared.Invoke(() => RunHeadFirstAttentionInner(
                result, qHeads, kHeads, vHeads, numHeads, numKVHeads, seqLen, kvLen, headDim, maskMode, scale));
        }

        private static bool RunHeadFirstAttentionInner(
            Tensor result, Tensor qHeads, Tensor kHeads, Tensor vHeads,
            int numHeads, int numKVHeads, int seqLen, int kvLen, int headDim, string maskMode, float scale)
        {
            MlxNative.MlxArray qView = default;
            MlxNative.MlxArray kView = default;
            MlxNative.MlxArray vView = default;
            MlxNative.MlxArray qCompact = default;
            MlxNative.MlxArray kCompact = default;
            MlxNative.MlxArray vCompact = default;
            MlxNative.MlxArray q4 = default;
            MlxNative.MlxArray k4 = default;
            MlxNative.MlxArray v4 = default;
            MlxNative.MlxArray kF32 = default;
            MlxNative.MlxArray vF32 = default;
            MlxNative.MlxArray attention = default;
            MlxNative.MlxArray seqMajor = default;
            MlxNative.MlxArray contiguous = default;
            MlxNative.MlxArray flat = default;

            try
            {
                qView = GetView(qHeads);
                kView = GetView(kHeads);
                vView = GetView(vHeads);

                MlxNative.MlxArray qInput = qView;
                MlxNative.MlxArray kInputView = kView;
                MlxNative.MlxArray vInputView = vView;
                if (!qHeads.IsContiguous())
                {
                    qCompact = MlxNative.Contiguous(qView);
                    qInput = qCompact;
                }
                if (!kHeads.IsContiguous())
                {
                    kCompact = MlxNative.Contiguous(kView);
                    kInputView = kCompact;
                }
                if (!vHeads.IsContiguous())
                {
                    vCompact = MlxNative.Contiguous(vView);
                    vInputView = vCompact;
                }

                q4 = MlxNative.Reshape(qInput, new[] { 1, numHeads, seqLen, headDim });
                k4 = MlxNative.Reshape(kInputView, new[] { 1, numKVHeads, kvLen, headDim });
                v4 = MlxNative.Reshape(vInputView, new[] { 1, numKVHeads, kvLen, headDim });

                MlxNative.MlxArray kInput = k4;
                MlxNative.MlxArray vInput = v4;
                if (kHeads.ElementType != DType.Float32)
                {
                    kF32 = MlxNative.Astype(k4, DType.Float32);
                    kInput = kF32;
                }
                if (vHeads.ElementType != DType.Float32)
                {
                    vF32 = MlxNative.Astype(v4, DType.Float32);
                    vInput = vF32;
                }

                attention = MlxNative.FastScaledDotProductAttention(
                    q4,
                    kInput,
                    vInput,
                    scale,
                    maskMode ?? string.Empty,
                    default);
                seqMajor = MlxNative.Transpose(attention, new[] { 0, 2, 1, 3 });
                contiguous = MlxNative.Contiguous(seqMajor);
                flat = MlxNative.Reshape(contiguous, new[] { seqLen, numHeads * headDim });
                SetDeviceResult(result, flat);
                flat = default;
                return true;
            }
            catch
            {
                return false;
            }
            finally
            {
                MlxNative.FreeArray(qView);
                MlxNative.FreeArray(kView);
                MlxNative.FreeArray(vView);
                MlxNative.FreeArray(qCompact);
                MlxNative.FreeArray(kCompact);
                MlxNative.FreeArray(vCompact);
                MlxNative.FreeArray(q4);
                MlxNative.FreeArray(k4);
                MlxNative.FreeArray(v4);
                MlxNative.FreeArray(kF32);
                MlxNative.FreeArray(vF32);
                MlxNative.FreeArray(attention);
                MlxNative.FreeArray(seqMajor);
                MlxNative.FreeArray(contiguous);
                MlxNative.FreeArray(flat);
            }
        }

        private static bool CanUseFastAttention(int numHeads, int numKVHeads, int seqLen, int kvLen, int headDim)
        {
            if (seqLen <= 0 || kvLen <= 0 || seqLen > kvLen || numKVHeads <= 0 || numHeads % numKVHeads != 0)
                return false;

            // mx.fast.scaled_dot_product_attention dispatches to either the
            // vector (seqLen<=8) or tiled-matrix (seqLen>8) Metal kernel
            // depending on shape. Both paths now support head_dim ∈
            // {64, 80, 96, 128, 256} and (for the vector kernel) 512, with
            // arbitrary kv length. We mirror omlx and dispatch any head
            // dim within MLX's documented range; the caller's try/catch
            // around FastScaledDotProductAttention provides a safe
            // fallback if MLX rejects a shape at runtime.
            int maxHeadDim = MaxFastAttentionHeadDim();
            if (headDim <= 0 || headDim > Math.Max(512, maxHeadDim))
                return false;

            return true;
        }

        private static int MaxFastAttentionHeadDim()
        {
            string value = Environment.GetEnvironmentVariable("TS_MLX_SDPA_MAX_HEAD_DIM");
            if (!string.IsNullOrWhiteSpace(value) && int.TryParse(value, out int parsed) && parsed > 0)
                return parsed;
            return 256;
        }

        private static bool CanUseResult(Tensor tensor)
        {
            return tensor != null
                && tensor.Storage is MlxStorage
                && tensor.ElementType == DType.Float32
                && tensor.IsContiguous();
        }

        private static bool CanUseAttentionTensor(Tensor tensor)
        {
            return tensor != null
                && tensor.Storage is MlxStorage
                && (tensor.ElementType == DType.Float32 || tensor.ElementType == DType.Float16);
        }

        private static MlxNative.MlxArray GetView(Tensor tensor)
        {
            return ((MlxStorage)tensor.Storage).CreateArrayView(tensor);
        }

        private static void SetDeviceResult(Tensor tensor, MlxNative.MlxArray output)
        {
            MlxStorage storage = (MlxStorage)tensor.Storage;
            if (tensor.StorageOffset == 0 && tensor.Storage.ElementCount == tensor.ElementCount())
            {
                storage.ReplaceDeviceArray(output);
            }
            else
            {
                storage.UpdateDeviceSlice(tensor, output);
                MlxNative.FreeArray(output);
            }
        }
    }
}
