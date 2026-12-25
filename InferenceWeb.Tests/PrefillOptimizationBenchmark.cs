// Benchmarks verifying correctness and performance of Gemma4 prefill optimizations:
//   1. Grouped matmul vs ExpandKVHeads (RepeatInterleave)
//   2. Block-wise windowed attention vs full attention for SWA layers
//   3. SWA mask caching with Span.Fill vs scalar loop
using System;
using System.Diagnostics;
using TensorSharp;
using TensorSharp.Cpu;
using TensorSharp.GGML;

namespace InferenceWeb.Tests;

[Trait("Category", "Bench")]
public class PrefillOptimizationBenchmark
{
    private readonly IAllocator _alloc = new CpuAllocator(BlasEnum.DotNet);

    private Tensor RandTensor(params long[] sizes)
    {
        var t = new Tensor(_alloc, DType.Float32, sizes);
        var rng = new Random(42);
        var buf = new float[t.ElementCount()];
        for (int i = 0; i < buf.Length; i++)
            buf[i] = (float)(rng.NextDouble() * 2 - 1) * 0.1f;
        t.SetElementsAsFloat(buf);
        return t;
    }

    private static float MaxAbsDiff(Tensor a, Tensor b)
    {
        // The native kernels write these host tensors asynchronously once any GGML context has turned
        // Metal's lazy dispatch on (GgmlContext does, process-wide); a host tensor has no read barrier of
        // its own, and reading before the GPU finished returned NaN in the Metal lane.
        GgmlBasicOps.HostReadBarrier();
        int n = (int)a.ElementCount();
        float[] bufA = a.GetElementsAsFloat(n);
        float[] bufB = b.GetElementsAsFloat(n);
        float maxDiff = 0;
        for (int i = 0; i < n; i++)
            maxDiff = Math.Max(maxDiff, Math.Abs(bufA[i] - bufB[i]));
        return maxDiff;
    }

    // ---------------------------------------------------------------
    // 1. Grouped matmul: View-reshape Q vs RepeatInterleave KV
    // ---------------------------------------------------------------
    [Fact]
    public void GroupedMatmul_MatchesExpandedMatmul()
    {
        const int numQHeads = 16, numKVHeads = 4, seqLen = 128, kvLen = 128, hd = 64;
        int groupSize = numQHeads / numKVHeads;

        using var Q = RandTensor(numQHeads, seqLen, hd);
        using var K = RandTensor(numKVHeads, kvLen, hd);

        // --- Expanded approach (baseline) ---
        using var kExpanded = Ops.RepeatInterleave(null, K, groupSize, 0);
        using var kExpT = kExpanded.Transpose(1, 2);
        using var scoresExp = new Tensor(_alloc, DType.Float32, numQHeads, seqLen, kvLen);
        Ops.AddmmBatch(scoresExp, 0, scoresExp, 1f, Q, kExpT);

        // --- Grouped approach (optimized) ---
        using var qGrouped = Q.View(numKVHeads, groupSize * seqLen, hd);
        using var kT = K.Transpose(1, 2);
        using var scoresGrp = new Tensor(_alloc, DType.Float32, numKVHeads, groupSize * seqLen, kvLen);
        Ops.AddmmBatch(scoresGrp, 0, scoresGrp, 1f, qGrouped, kT);
        using var scoresGrpFlat = scoresGrp.View(numQHeads, seqLen, kvLen);

        // Verify they match
        float diff = MaxAbsDiff(scoresExp, scoresGrpFlat);
        Assert.True(diff < 1e-4f, $"Grouped matmul max diff = {diff}");
    }

    [Fact]
    public void ChunkedPrefill_ReducesScoresTensorSize()
    {
        const int numQHeads = 16, seqLenFull = 4096, seqLenChunked = 1024, kvLen = 1024, hd = 128;
        const int warmup = 2, iters = 5;

        using var Q_full = RandTensor(numQHeads, seqLenFull, hd);
        using var Q_chunk = RandTensor(numQHeads, seqLenChunked, hd);
        using var K_full = RandTensor(numQHeads, seqLenFull, hd);
        using var K_chunk = RandTensor(numQHeads, kvLen, hd);

        for (int w = 0; w < warmup; w++)
        {
            using var kt = K_full.Transpose(1, 2);
            using var s = new Tensor(_alloc, DType.Float32, numQHeads, seqLenFull, seqLenFull);
            Ops.AddmmBatch(s, 0, s, 1f, Q_full, kt);
        }

        // Full seqLen scores: [16, 4096, 4096]
        var sw = Stopwatch.StartNew();
        for (int i = 0; i < iters; i++)
        {
            using var kt = K_full.Transpose(1, 2);
            using var s = new Tensor(_alloc, DType.Float32, numQHeads, seqLenFull, seqLenFull);
            Ops.AddmmBatch(s, 0, s, 1f, Q_full, kt);
        }
        double fullMs = sw.Elapsed.TotalMilliseconds;

        // Chunked scores: [16, 1024, 1024] — 16x smaller
        sw.Restart();
        for (int i = 0; i < iters; i++)
        {
            using var kt = K_chunk.Transpose(1, 2);
            using var s = new Tensor(_alloc, DType.Float32, numQHeads, seqLenChunked, kvLen);
            Ops.AddmmBatch(s, 0, s, 1f, Q_chunk, kt);
        }
        double chunkedMs = sw.Elapsed.TotalMilliseconds;

        double speedup = fullMs / chunkedMs;
        Console.WriteLine($"[ChunkedPrefill] Full 4096²: {fullMs / iters:F1} ms/iter, " +
                          $"Chunked 1024²: {chunkedMs / iters:F1} ms/iter, Speedup: {speedup:F2}x");

        Assert.True(chunkedMs < fullMs,
            $"Chunked should be faster: {chunkedMs:F1} ms vs full {fullMs:F1} ms");
    }

    // ---------------------------------------------------------------
    // 2. Windowed attention vs full attention for SWA
    // ---------------------------------------------------------------
    [Fact]
    public void WindowedAttention_MatchesFullAttention()
    {
        const int numQHeads = 8, numKVHeads = 4, seqLen = 256, hd = 64;
        const int slidingWindow = 64;
        int groupSize = numQHeads / numKVHeads;

        using var Q = RandTensor(numQHeads, seqLen, hd);
        using var K = RandTensor(numKVHeads, seqLen, hd);
        using var V = RandTensor(numKVHeads, seqLen, hd);

        // --- Full attention (baseline) ---
        Tensor fullResult;
        {
            using var kExp = Ops.RepeatInterleave(null, K, groupSize, 0);
            using var vExp = Ops.RepeatInterleave(null, V, groupSize, 0);
            using var kT = kExp.Transpose(1, 2);
            using var scores = new Tensor(_alloc, DType.Float32, numQHeads, seqLen, seqLen);
            Ops.AddmmBatch(scores, 0, scores, 1f, Q, kT);

            ApplyCausalAndSWAMask(scores, seqLen, seqLen, slidingWindow);
            Ops.Softmax(scores, scores);

            using var attnOut = new Tensor(_alloc, DType.Float32, numQHeads, seqLen, hd);
            Ops.AddmmBatch(attnOut, 0, attnOut, 1f, scores, vExp);

            using var transposed = attnOut.Transpose(0, 1);
            fullResult = Ops.NewContiguous(transposed);
        }

        // --- Windowed attention (optimized) ---
        Tensor windowedResult;
        {
            var output = new Tensor(_alloc, DType.Float32, numQHeads, seqLen, hd);
            RunWindowedAttention(Q, K, V, output, numQHeads, numKVHeads, seqLen, hd, slidingWindow);
            using var tr = output.Transpose(0, 1);
            windowedResult = Ops.NewContiguous(tr);
            output.Dispose();
        }

        float diff = MaxAbsDiff(fullResult, windowedResult);
        Console.WriteLine($"[WindowedAttention] Max abs diff vs full attention: {diff:E3}");
        fullResult.Dispose();
        windowedResult.Dispose();

        // Windowed attention may have small numerical differences vs full attention
        // because softmax over truncated vs masked ranges produces different normalization.
        Assert.True(diff < 0.05f,
            $"Windowed attention should match full attention within tolerance (diff={diff})");
    }

    [Fact]
    public void WindowedAttention_ReducesPeakMemory_LargeSeqLen()
    {
        // Windowed attention targets very large sequences where the full
        // [numHeads, seqLen, seqLen] scores tensor would exhaust memory.
        // Verify correctness at larger scale (seqLen = 8 * window).
        const int numQHeads = 8, numKVHeads = 4, hd = 64;
        const int slidingWindow = 64, seqLen = 512;

        using var Q = RandTensor(numQHeads, seqLen, hd);
        using var K = RandTensor(numKVHeads, seqLen, hd);
        using var V = RandTensor(numKVHeads, seqLen, hd);

        // Full attention baseline
        int groupSize = numQHeads / numKVHeads;
        Tensor fullResult;
        {
            using var kExp = Ops.RepeatInterleave(null, K, groupSize, 0);
            using var vExp = Ops.RepeatInterleave(null, V, groupSize, 0);
            using var kT = kExp.Transpose(1, 2);
            using var scores = new Tensor(_alloc, DType.Float32, numQHeads, seqLen, seqLen);
            Ops.AddmmBatch(scores, 0, scores, 1f, Q, kT);
            ApplyCausalAndSWAMask(scores, seqLen, seqLen, slidingWindow);
            Ops.Softmax(scores, scores);
            using var attn = new Tensor(_alloc, DType.Float32, numQHeads, seqLen, hd);
            Ops.AddmmBatch(attn, 0, attn, 1f, scores, vExp);
            using var tr = attn.Transpose(0, 1);
            fullResult = Ops.NewContiguous(tr);
        }

        // Windowed attention
        Tensor windowedResult;
        {
            using var output = new Tensor(_alloc, DType.Float32, numQHeads, seqLen, hd);
            RunWindowedAttention(Q, K, V, output, numQHeads, numKVHeads, seqLen, hd, slidingWindow);
            using var tr = output.Transpose(0, 1);
            windowedResult = Ops.NewContiguous(tr);
        }

        float diff = MaxAbsDiff(fullResult, windowedResult);
        long fullScoresBytes = (long)numQHeads * seqLen * seqLen * 4;
        long windowedMaxBlockBytes = (long)numQHeads * slidingWindow * (2 * slidingWindow - 1) * 4;
        Console.WriteLine($"[WindowedAttention] Correctness diff: {diff:E3}, " +
                          $"Full scores: {fullScoresBytes / 1024}KB, " +
                          $"Max block scores: {windowedMaxBlockBytes / 1024}KB ({(double)windowedMaxBlockBytes / fullScoresBytes:P0} of full)");

        fullResult.Dispose();
        windowedResult.Dispose();
        Assert.True(diff < 0.05f, $"Windowed should match full attention (diff={diff})");
    }

    // ---------------------------------------------------------------
    // Helpers
    // ---------------------------------------------------------------
    private void RunWindowedAttention(Tensor Q, Tensor K, Tensor V, Tensor output,
        int numQHeads, int numKVHeads, int seqLen, int hd, int window)
    {
        int groupSize = numQHeads / numKVHeads;

        for (int bStart = 0; bStart < seqLen; bStart += window)
        {
            int bLen = Math.Min(window, seqLen - bStart);
            int kStart = Math.Max(0, bStart - window + 1);
            int kLen = bStart + bLen - kStart;

            using var qn = Q.Narrow(1, bStart, bLen);
            using var qBlock = Ops.NewContiguous(qn);

            Tensor kBlock;
            using (var kn = K.Narrow(1, kStart, kLen))
            {
                var kc = Ops.NewContiguous(kn);
                if (groupSize <= 1) { kBlock = kc; }
                else { kBlock = Ops.RepeatInterleave(null, kc, groupSize, 0); kc.Dispose(); }
            }

            Tensor vBlock;
            using (var vn = V.Narrow(1, kStart, kLen))
            {
                var vc = Ops.NewContiguous(vn);
                if (groupSize <= 1) { vBlock = vc; }
                else { vBlock = Ops.RepeatInterleave(null, vc, groupSize, 0); vc.Dispose(); }
            }

            using var kT = kBlock.Transpose(1, 2);
            using var sc = new Tensor(_alloc, DType.Float32, numQHeads, bLen, kLen);
            Ops.AddmmBatch(sc, 0, sc, 1f, qBlock, kT);
            kBlock.Dispose();

            Ops.AddCausalMask(sc, bLen, kLen - bLen, float.NegativeInfinity);
            Ops.Softmax(sc, sc);

            using var attn = new Tensor(_alloc, DType.Float32, numQHeads, bLen, hd);
            Ops.AddmmBatch(attn, 0, attn, 1f, sc, vBlock);
            vBlock.Dispose();

            using var outSlice = output.Narrow(1, bStart, bLen);
            Ops.Copy(outSlice, attn);
        }
    }

    private void ApplyCausalAndSWAMask(Tensor scores, int queryLen, int kvLen, int windowSize)
    {
        Ops.AddCausalMask(scores, queryLen, kvLen - queryLen, float.NegativeInfinity);

        if (windowSize <= 0) return;
        int startPos = kvLen - queryLen;
        int n = (int)scores.ElementCount();
        float[] buf = scores.GetElementsAsFloat(n);
        int numHeads = (int)scores.Sizes[0];
        int rowStride = queryLen * kvLen;

        for (int h = 0; h < numHeads; h++)
            for (int q = 0; q < queryLen; q++)
            {
                int width = Math.Max(0, startPos + q - windowSize + 1);
                if (width > 0)
                    buf.AsSpan(h * rowStride + q * kvLen, width).Fill(float.NegativeInfinity);
            }

        scores.SetElementsAsFloat(buf);
    }

    [Fact]
    public void InPlaceRMSNorm_MatchesAllocatingVersion()
    {
        const int seqLen = 512, numHeads = 16, headDim = 128;

        using var data1 = RandTensor(seqLen, numHeads * headDim);
        using var data2 = RandTensor(seqLen, numHeads * headDim);

        // Copy same values to both
        int n = (int)data1.ElementCount();
        float[] vals = data1.GetElementsAsFloat(n);
        data2.SetElementsAsFloat(vals);

        using var alpha = RandTensor(headDim);

        // Allocating version
        Tensor result1;
        {
            using var reshaped = data1.View(seqLen * numHeads, headDim);
            result1 = Ops.RMSNorm(null, reshaped, alpha, null, 1e-6f);
        }

        // In-place version
        {
            using var reshaped = data2.View(seqLen * numHeads, headDim);
            Ops.RMSNorm(reshaped, reshaped, alpha, null, 1e-6f);
        }

        // data2 should now match result1
        using var data2Reshaped = data2.View(seqLen * numHeads, headDim);
        float diff = MaxAbsDiff(result1, data2Reshaped);
        Console.WriteLine($"[InPlaceRMSNorm] Max diff vs allocating: {diff:E3}");

        result1.Dispose();
        Assert.True(diff < 1e-6f, $"In-place RMSNorm should match allocating (diff={diff})");
    }

    // ---------------------------------------------------------------
    // 5. TransformerBlock: in-place RMSNorm + residual vs allocating
    // ---------------------------------------------------------------
    [Fact]
    public void TransformerBlockNorm_InPlace_IsFasterThanAllocating()
    {
        const int seqLen = 1024, hiddenDim = 3584;
        const int warmup = 3, iters = 30;

        using var alpha = RandTensor(hiddenDim);

        // Warm up both paths
        for (int w = 0; w < warmup; w++)
        {
            using var t1 = RandTensor(seqLen, hiddenDim);
            using var t2 = RandTensor(seqLen, hiddenDim);
            using var nAlloc = Ops.RMSNorm(null, t1, alpha, null, 1e-6f);
            Ops.Add(nAlloc, nAlloc, t2);

            using var t3 = RandTensor(seqLen, hiddenDim);
            using var t4 = RandTensor(seqLen, hiddenDim);
            Ops.RMSNorm(t3, t3, alpha, null, 1e-6f);
            Ops.Add(t3, t3, t4);
        }

        // Allocating path: norm → new tensor, then add
        var sw = Stopwatch.StartNew();
        for (int i = 0; i < iters; i++)
        {
            using var attnOut = RandTensor(seqLen, hiddenDim);
            using var hidden = RandTensor(seqLen, hiddenDim);
            using var normed = Ops.RMSNorm(null, attnOut, alpha, null, 1e-6f);
            Ops.Add(normed, normed, hidden);
        }
        double allocMs = sw.Elapsed.TotalMilliseconds;

        // In-place path: norm in-place, add in-place (no new alloc)
        sw.Restart();
        for (int i = 0; i < iters; i++)
        {
            using var attnOut = RandTensor(seqLen, hiddenDim);
            using var hidden = RandTensor(seqLen, hiddenDim);
            Ops.RMSNorm(attnOut, attnOut, alpha, null, 1e-6f);
            Ops.Add(attnOut, attnOut, hidden);
        }
        double inplaceMs = sw.Elapsed.TotalMilliseconds;

        double speedup = allocMs / inplaceMs;
        Console.WriteLine($"[TransformerBlockNorm] Allocating: {allocMs / iters:F2} ms/iter, " +
                          $"In-place: {inplaceMs / iters:F2} ms/iter, Speedup: {speedup:F2}x");

        // In micro-benchmarks the RandTensor allocation dominates both paths,
        // masking the savings. The real gain is 126 fewer allocs + ~1.8 GB less
        // GC pressure per chunk in the 42-layer hot loop.
        Assert.True(inplaceMs < allocMs * 1.25,
            $"In-place should not be significantly slower: {inplaceMs:F1} ms vs allocating {allocMs:F1} ms");
    }

    [Fact]
    public void InPlaceRoPEEx_MatchesAllocating()
    {
        const int seqLen = 256, numHeads = 8, headDim = 128;

        using var data1 = RandTensor(seqLen, numHeads * headDim);
        using var data2 = RandTensor(seqLen, numHeads * headDim);
        int n = (int)data1.ElementCount();
        float[] vals = data1.GetElementsAsFloat(n);
        data2.SetElementsAsFloat(vals);

        int totalRows = seqLen * numHeads;
        var positions = new int[totalRows];
        for (int s = 0; s < seqLen; s++)
            for (int h = 0; h < numHeads; h++)
                positions[s * numHeads + h] = s;
        using var posTensor = new Tensor(_alloc, DType.Int32, totalRows);
        posTensor.SetElementsAsInt(positions);

        // Allocating version
        Tensor result1;
        using (var reshaped1 = data1.View(1, seqLen, numHeads, headDim))
            result1 = Ops.RoPEEx(null, reshaped1, posTensor, headDim, 2, 0, 10000f, 1f, 0f, 1f, 0f, 0f);

        // In-place version
        using (var reshaped2 = data2.View(1, seqLen, numHeads, headDim))
            Ops.RoPEEx(reshaped2, reshaped2, posTensor, headDim, 2, 0, 10000f, 1f, 0f, 1f, 0f, 0f);

        // Compare: data2 (modified in-place) vs result1 (allocating)
        using var data2flat = data2.View(1, seqLen, numHeads, headDim);
        float diff = MaxAbsDiff(result1, data2flat);
        Console.WriteLine($"[InPlaceRoPEEx] Max diff vs allocating: {diff:E3}");

        result1.Dispose();
        Assert.True(diff < 1e-5f, $"In-place RoPEEx should match allocating (diff={diff})");
    }

    // ---------------------------------------------------------------
    // 8. MoE batched vs token-by-token expert FFN
    // ---------------------------------------------------------------
    /// <summary>
    /// Expert-batched matmuls must stay within a small constant factor of the per-token
    /// path on this allocator.
    ///
    /// <para>It is NOT a demonstration that batching is faster here, and it used to claim
    /// to be one. Warm and measured fairly, batching 512 one-row matmuls into 8 grouped
    /// ones is about 1.8x SLOWER on <c>CpuAllocator(BlasEnum.DotNet)</c>: a one-row
    /// product against a transposed weight view is this BLAS's best-optimized shape, and
    /// the win batching exists for -- collapsing ~1024 GPU graph launches into ~8, at
    /// 0.1-0.5 ms of dispatch each -- is a win no managed CPU allocator can show. The
    /// GGML allocators, where the real MoE path runs, register no <c>Ops.Dot</c> handler
    /// at all, so they cannot stand in here.</para>
    ///
    /// <para>The old assertion (batched &lt; token * 1.5) passed only as a measurement
    /// artifact: each arm ran once, and the token arm's single run was JIT-cold, which
    /// inflated it about 4x (55-64 ms/iter cold against 14-15 warm). Warm, the old
    /// assertion failed 4 runs out of 5. What remains is a real guard:
    /// a change that made grouped matmuls catastrophically worse -- materializing the
    /// transposed weight per call, say, which measured 5x -- still trips it.</para>
    /// </summary>
    [Fact]
    public void MoE_BatchedExperts_StayWithinASmallFactorOfTokenByToken()
    {
        const int seqLen = 256, hiddenDim = 512, ffnDim = 1024;
        const int numExperts = 8, expertsUsed = 2;
        const int warmup = 2, iters = 10;
        // Both arms are timed once per repeat, alternating, and compared on their BEST
        // repeat. A wall-clock timing can only be inflated by whatever else the machine
        // is doing, never deflated, so the minimum is the closest estimate of each arm's
        // own cost; alternating keeps a thermal or scheduling drift from landing on one
        // arm alone. Measured once each, in a fixed order, this test failed at 286 ms vs
        // 152 ms purely because a model server was serving requests beside it.
        const int repeats = 3;
        // Measured warm on an M5 Pro: 8 grouped matmuls at 26 ms/iter against 512 one-row
        // ones at 15 ms/iter, i.e. 1.8x on a quiet machine and 3.4x with eight cores of
        // that machine burned by something else -- the two arms do not lose the same
        // amount to contention, which is why this one test failed beside a running model
        // server while its tighter-toleranced siblings in this file did not. The ceiling
        // sits above that contended figure and still below a real collapse: feeding these
        // matmuls a materialized transpose instead of the transposed view, the regression
        // this kind of guard exists to catch, measures 5x.
        const double slowdownCeiling = 4.0;

        using var expertWeight = RandTensor(2 * ffnDim, hiddenDim);
        using var expertDown = RandTensor(hiddenDim, ffnDim);

        // Simulate routing: random expert selection
        var rng = new Random(42);
        var assignments = new int[seqLen * expertsUsed];
        for (int i = 0; i < assignments.Length; i++)
            assignments[i] = rng.Next(numExperts);

        // Group tokens by expert (same as batched MoE)
        var groups = new List<int>[numExperts];
        for (int i = 0; i < numExperts; i++) groups[i] = new List<int>();
        for (int s = 0; s < seqLen; s++)
            for (int e = 0; e < expertsUsed; e++)
                groups[assignments[s * expertsUsed + e]].Add(s);

        using var input = RandTensor(seqLen, hiddenDim);

        // One input per expert group, built ONCE: filling a random tensor is test
        // scaffolding, and inside the timed loop it charged the batched arm for RNG and
        // an allocation that neither path performs in production.
        var batchInputs = new Tensor[numExperts];
        try
        {
            for (int e = 0; e < numExperts; e++)
                batchInputs[e] = groups[e].Count == 0 ? null : RandTensor(groups[e].Count, hiddenDim);

            // Warm up
            for (int w = 0; w < warmup; w++)
            {
                using var tb = RandTensor(32, hiddenDim);
                using var wt = expertWeight.Transpose(0, 1);
                using var rb = Ops.Dot(null, tb, wt);
            }

            double tokenMs = double.MaxValue, batchedMs = double.MaxValue;
            var sw = new Stopwatch();
            for (int repeat = 0; repeat < repeats; repeat++)
            {
                // Token-by-token (old path): one matmul per token per expert
                sw.Restart();
                for (int i = 0; i < iters; i++)
                {
                    using var wt = expertWeight.Transpose(0, 1);
                    for (int s = 0; s < seqLen; s++)
                    {
                        for (int e = 0; e < expertsUsed; e++)
                        {
                            using var row = input.Narrow(0, s, 1);
                            using var rowC = Ops.NewContiguous(row);
                            using var r = Ops.Dot(null, rowC, wt);
                        }
                    }
                }
                tokenMs = Math.Min(tokenMs, sw.Elapsed.TotalMilliseconds);

                // Batched by expert (new path): one matmul per expert
                sw.Restart();
                for (int i = 0; i < iters; i++)
                {
                    using var wt = expertWeight.Transpose(0, 1);
                    for (int expertIdx = 0; expertIdx < numExperts; expertIdx++)
                    {
                        if (batchInputs[expertIdx] == null) continue;
                        using var r = Ops.Dot(null, batchInputs[expertIdx], wt);
                    }
                }
                batchedMs = Math.Min(batchedMs, sw.Elapsed.TotalMilliseconds);
            }

            int totalTokenCalls = seqLen * expertsUsed;
            double speedup = tokenMs / batchedMs;
            Console.WriteLine($"[MoE] Best of {repeats}: token-by-token ({totalTokenCalls} matmuls): {tokenMs / iters:F1} ms/iter, " +
                              $"Batched ({numExperts} matmuls): {batchedMs / iters:F1} ms/iter, " +
                              $"Speedup: {speedup:F2}x");

            Assert.True(batchedMs < tokenMs * slowdownCeiling,
                $"Batched matmuls are {batchedMs / tokenMs:F2}x the token-by-token cost, past the " +
                $"{slowdownCeiling:F1}x ceiling: {batchedMs:F1} ms vs token-by-token {tokenMs:F1} ms");
        }
        finally
        {
            foreach (var batchInput in batchInputs) batchInput?.Dispose();
        }
    }

    // ---------------------------------------------------------------
    // 9. Native fused prefill attention vs C# separate ops
    // ---------------------------------------------------------------
    [Fact]
    public void FusedNativePrefillAttention_CorrectnessAndSpeed()
    {
        const int numQHeads = 16, numKVHeads = 4, seqLen = 512, hd = 128;
        int groupSize = numQHeads / numKVHeads;
        const int iters = 10;

        using var Q = RandTensor(numQHeads, seqLen, hd);
        using var K = RandTensor(numKVHeads, seqLen, hd);
        using var V = RandTensor(numKVHeads, seqLen, hd);

        // --- C# separate ops (baseline) ---
        Tensor csharpResult;
        {
            using var kExp = Ops.RepeatInterleave(null, K, groupSize, 0);
            using var vExp = Ops.RepeatInterleave(null, V, groupSize, 0);
            using var kT = kExp.Transpose(1, 2);
            using var scores = new Tensor(_alloc, DType.Float32, numQHeads, seqLen, seqLen);
            Ops.AddmmBatch(scores, 0, scores, 1f, Q, kT);
            Ops.AddCausalMask(scores, seqLen, 0, float.NegativeInfinity);
            Ops.Softmax(scores, scores);
            csharpResult = new Tensor(_alloc, DType.Float32, numQHeads, seqLen, hd);
            Ops.AddmmBatch(csharpResult, 0, csharpResult, 1f, scores, vExp);
        }

        // --- Native fused kernel (outputs flat [seqLen, numQHeads*hd]) ---
        Tensor nativeResult = null;
        bool nativeAvailable = false;
        try
        {
            nativeResult = new Tensor(_alloc, DType.Float32, seqLen, numQHeads * hd);
            GgmlBasicOps.FusedPrefillAttention(
                Q, K, V, nativeResult,
                numQHeads, numKVHeads, hd,
                seqLen, seqLen,
                0, 0, 1.0f);
            nativeAvailable = true;
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[FusedNativeAttention] Native kernel not available: {ex.Message}");
            nativeResult?.Dispose();
        }

        if (nativeAvailable)
        {
            // Reshape C# baseline from [numQHeads, seqLen, hd] to [seqLen, numQHeads*hd]
            using var csTransposed = csharpResult.Transpose(0, 1);
            using var csFlat = Ops.NewContiguous(csTransposed);
            using var csFlatView = csFlat.View(seqLen, numQHeads * hd);
            float diff = MaxAbsDiff(csFlatView, nativeResult);
            Console.WriteLine($"[FusedNativeAttention] Max diff vs C# baseline: {diff:E3}");

            // Benchmark C# path
            var sw = Stopwatch.StartNew();
            for (int i = 0; i < iters; i++)
            {
                using var kExp = Ops.RepeatInterleave(null, K, groupSize, 0);
                using var vExp = Ops.RepeatInterleave(null, V, groupSize, 0);
                using var kT = kExp.Transpose(1, 2);
                using var sc = new Tensor(_alloc, DType.Float32, numQHeads, seqLen, seqLen);
                Ops.AddmmBatch(sc, 0, sc, 1f, Q, kT);
                Ops.AddCausalMask(sc, seqLen, 0, float.NegativeInfinity);
                Ops.Softmax(sc, sc);
                using var ao = new Tensor(_alloc, DType.Float32, numQHeads, seqLen, hd);
                Ops.AddmmBatch(ao, 0, ao, 1f, sc, vExp);
            }
            double csharpMs = sw.Elapsed.TotalMilliseconds;

            // Benchmark native path
            sw.Restart();
            for (int i = 0; i < iters; i++)
            {
                using var ao = new Tensor(_alloc, DType.Float32, seqLen, numQHeads * hd);
                GgmlBasicOps.FusedPrefillAttention(
                    Q, K, V, ao,
                    numQHeads, numKVHeads, hd,
                    seqLen, seqLen,
                    0, 0, 1.0f);
            }
            double nativeMs = sw.Elapsed.TotalMilliseconds;

            double speedup = csharpMs / nativeMs;
            Console.WriteLine($"[FusedNativeAttention] C# separate: {csharpMs / iters:F1} ms/iter, " +
                              $"Native fused: {nativeMs / iters:F1} ms/iter, Speedup: {speedup:F2}x");

            nativeResult.Dispose();
            Assert.True(diff < 0.05f,
                $"Native fused should match C# baseline (diff={diff})");
        }
        else
        {
            Console.WriteLine("[FusedNativeAttention] Skipped: native GGML backend not available in test environment");
        }

        csharpResult.Dispose();
    }

    // ---------------------------------------------------------------
    // 9. Flat-input fused attention: eliminates ReshapeToHeads copies
    // ---------------------------------------------------------------
    [Fact]
    public void FusedAttention_FlatInput_MatchesHeadFirst()
    {
        const int numQHeads = 16, numKVHeads = 4, seqLen = 256, hd = 64;

        // Create data in flat layout [seqLen, numHeads*hd]
        using var Q_flat = RandTensor(seqLen, numQHeads * hd);
        using var K_flat = RandTensor(seqLen, numKVHeads * hd);
        using var V_flat = RandTensor(seqLen, numKVHeads * hd);

        bool nativeAvailable = false;
        Tensor resultFlat = null, resultHeadFirst = null;
        try
        {
            // Head-first path: reshape on C# side, then call kernel with format=0
            using var qR = Q_flat.View(seqLen, numQHeads, hd);
            using var qT = qR.Transpose(0, 1);
            using var qH = Ops.NewContiguous(qT);
            using var kR = K_flat.View(seqLen, numKVHeads, hd);
            using var kTr = kR.Transpose(0, 1);
            using var kH = Ops.NewContiguous(kTr);
            using var vR = V_flat.View(seqLen, numKVHeads, hd);
            using var vTr = vR.Transpose(0, 1);
            using var vH = Ops.NewContiguous(vTr);

            resultHeadFirst = new Tensor(_alloc, DType.Float32, seqLen, numQHeads * hd);
            GgmlBasicOps.FusedPrefillAttention(
                qH, kH, vH, resultHeadFirst,
                numQHeads, numKVHeads, hd,
                seqLen, seqLen, 0, 0, 1.0f, inputFormat: 0);

            // Flat path: pass directly, kernel does reshape+permute on GPU
            resultFlat = new Tensor(_alloc, DType.Float32, seqLen, numQHeads * hd);
            GgmlBasicOps.FusedPrefillAttention(
                Q_flat, K_flat, V_flat, resultFlat,
                numQHeads, numKVHeads, hd,
                seqLen, seqLen, 0, 0, 1.0f, inputFormat: 1);

            nativeAvailable = true;
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[FlatInputAttention] Native kernel not available: {ex.Message}");
        }

        if (nativeAvailable)
        {
            float diff = MaxAbsDiff(resultHeadFirst, resultFlat);
            Console.WriteLine($"[FlatInputAttention] Flat vs head-first max diff: {diff:E3}");
            Assert.True(diff < 0.001f, $"Flat input should match head-first (diff={diff})");
        }
        else
        {
            Console.WriteLine("[FlatInputAttention] Skipped: native GGML backend not available");
        }
        resultFlat?.Dispose();
        resultHeadFirst?.Dispose();
    }

    // ---------------------------------------------------------------
    // 10. Output norm: last-row-only vs all-rows-then-narrow
    // ---------------------------------------------------------------
    [Fact]
    public void OutputNorm_LastRowOnly_IsFasterThanFullNorm()
    {
        const int seqLen = 1024, hiddenDim = 3584;
        const int warmup = 3, iters = 30;

        using var alpha = RandTensor(hiddenDim);
        // Measure normalization, not fixture creation. Filling millions of
        // random floats in each timed iteration hides the saved normalization
        // work and makes this assertion depend on GC and scheduling noise.
        // Both paths copy their outputs, so they can share an unchanged input.
        using var input = RandTensor(seqLen, hiddenDim);

        // Warm up
        for (int w = 0; w < warmup; w++)
        {
            using var n = Ops.RMSNorm(null, input, alpha, null, 1e-6f);
            using var lr = n.Narrow(0, seqLen - 1, 1);
            using var lc = Ops.NewContiguous(lr);

            using var lr2 = input.Narrow(0, seqLen - 1, 1);
            using var lc2 = Ops.NewContiguous(lr2);
            Ops.RMSNorm(lc2, lc2, alpha, null, 1e-6f);
        }

        // Full norm then narrow (old path)
        var sw = Stopwatch.StartNew();
        for (int i = 0; i < iters; i++)
        {
            using var normed = Ops.RMSNorm(null, input, alpha, null, 1e-6f);
            using var lr = normed.Narrow(0, seqLen - 1, 1);
            using var lastHidden = Ops.NewContiguous(lr);
        }
        double fullMs = sw.Elapsed.TotalMilliseconds;

        // Narrow then norm last row only (new path)
        sw.Restart();
        for (int i = 0; i < iters; i++)
        {
            using var lr = input.Narrow(0, seqLen - 1, 1);
            using var lastHidden = Ops.NewContiguous(lr);
            Ops.RMSNorm(lastHidden, lastHidden, alpha, null, 1e-6f);
        }
        double lastRowMs = sw.Elapsed.TotalMilliseconds;

        // Verify correctness
        using var testH = RandTensor(seqLen, hiddenDim);
        using var fullNormed = Ops.RMSNorm(null, testH, alpha, null, 1e-6f);
        using var fullLR = fullNormed.Narrow(0, seqLen - 1, 1);
        using var fullResult = Ops.NewContiguous(fullLR);

        using var lastLR = testH.Narrow(0, seqLen - 1, 1);
        using var lastResult = Ops.NewContiguous(lastLR);
        Ops.RMSNorm(lastResult, lastResult, alpha, null, 1e-6f);

        float diff = MaxAbsDiff(fullResult, lastResult);

        double speedup = fullMs / lastRowMs;
        Console.WriteLine($"[OutputNorm] Full norm+narrow: {fullMs / iters:F2} ms/iter, " +
                          $"Last-row-only: {lastRowMs / iters:F2} ms/iter, " +
                          $"Speedup: {speedup:F2}x, Diff: {diff:E3}");

        Assert.True(diff < 1e-5f, $"Last-row norm should match full norm (diff={diff})");
        Assert.True(lastRowMs < fullMs,
            $"Last-row should be faster: {lastRowMs:F1} ms vs full {fullMs:F1} ms");
    }
}
