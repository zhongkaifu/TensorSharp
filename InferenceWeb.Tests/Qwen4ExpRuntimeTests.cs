// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Qwen3.8-Flash-Next (qwen4exp) on the shared decoder runtime against goldens of the deleted Qwen4ExpModel
// (Fixtures/Qwen4ExpLegacy) on the synthetic checkpoint:
// hyper-connections, the sigmoid-gated recurrence, gated attention, the PLE layer (its n-gram and conv
// histories across steps) and the shared-expert MoE.

using TensorSharp;
using TensorSharp.GGML;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

public sealed class Qwen4ExpRuntimeTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("q4e-runtime").FullName;

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    // An EOS (255) inside the prompt cuts the n-gram context after it.
    private static readonly int[] Prompt = { 1, 17, 33, 2, 99, 5, 255, 45, 12, 200, 7, 63, 88, 31 };
    private static readonly int[] Decode = { 41, 9, 130, 77 };

    // A top-k of 64 blocks keeps the QSA layers dense (exact) for these lengths. Qwen4ExpModel's per-layer path
    // (the managed CPU) has no QSA layers at all.
    private string Fixture(bool qsa = true) => Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, $"q4e-{qsa}.gguf"), indexerTopK: 64, qsa: qsa);

    [Theory]
    [InlineData(512)]
    [InlineData(256)]
    public void UnifiedPrefillAllocationFallbackLearnsTheLargestSuccessfulHalf(int fits)
    {
        using var dtype = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        string path = Fixture();
        using var recovering = new Qwen4ExpRuntimeModel(path, BackendType.Cpu);
        using var reference = new Qwen4ExpRuntimeModel(path, BackendType.Cpu);
        string[] ids = ["prompt"];
        const int firstRows = 1024, nextRows = 640;
        int[] tokens = Enumerable.Range(0, firstRows + nextRows).Select(i => Prompt[i % Prompt.Length]).ToArray();
        recovering.EnsureSequenceSlot(ids[0], tokens.Length);
        reference.EnsureSequenceSlot(ids[0], tokens.Length);

        var attempts = new List<int>();
        recovering.ForwardAllocationFailureForTests = (_, rows) =>
        {
            int width = Assert.Single(rows);
            attempts.Add(width);
            return width > fits;
        };

        var actual = new float[1][];
        var expected = new float[1][];
        void CheckForward(int start, int end)
        {
            Assert.True(recovering.TryForwardUnified(ids, [tokens[start..end]], [start], actual));
            for (int at = start; at < end; at += fits)
                Assert.True(reference.TryForwardUnified(ids, [tokens[at..Math.Min(at + fits, end)]], [at], expected));
            Assert.Equal(expected[0], actual[0]);
        }

        CheckForward(0, firstRows);
        Assert.Equal(fits == 512 ? [1024, 1024, 512, 512] : new[] { 1024, 1024, 512, 512, 256, 256, 256, 256 }, attempts);
        attempts.Clear();

        CheckForward(firstRows, tokens.Length);
        Assert.Equal(fits == 512 ? [512, 128] : new[] { 256, 256, 128 }, attempts);
    }

    [GgmlFact(BackendType.GgmlCpu)]
    public void CoalescedPlePrefillPreservesGgufPromptAndContinuation()
    {
        using var env = new EnvScope();
        env.Set("MAX_CONTEXT", "320");
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "ple-rows.gguf"),
            qsa: false, expertCount: 2, expertUsedCount: 1);
        // Eight PLE heads per token. Include EOS resets and change the n-grams across the chunk boundary.
        int[] first = Enumerable.Range(0, 128).Select(i => Prompt[i % Prompt.Length]).ToArray();
        int[] next = Enumerable.Range(0, 130).Select(i => Decode[i % Decode.Length]).ToArray();

        int[][] Run(bool coalesce)
        {
            using var model = new Qwen4ExpRuntimeModel(path, BackendType.GgmlCpu) { CoalescePlePrefillForTests = coalesce };
            model.PrepareNextPrefillChunk(next, first.Length);
            int[] firstLogits = Bits(model.ForwardRefill(first));
            // A scheduler may hold the final token out of a prefetched chunk.
            int[] secondLogits = Bits(model.Forward(next[..^1]));
            Assert.Equal(1L, model.PlePrefetchHitsForTests);
            long gathered = model.CoalescedPleReadsForTests;
            if (coalesce) Assert.True(gathered >= 2, $"Expected reuse in the synchronous and prefetched gathers, got {gathered}.");
            else Assert.Equal(0L, gathered);
            int[] continuation = Bits(model.Forward([next[^1]]));
            Assert.Equal(gathered, model.CoalescedPleReadsForTests);
            return [firstLogits, secondLogits, continuation];
        }

        static int[] Bits(float[] logits)
        {
            Assert.All(logits, value => Assert.True(float.IsFinite(value)));
            return logits.Select(BitConverter.SingleToInt32Bits).ToArray();
        }

        int[][] baseline = Run(false), candidate = Run(true);
        for (int i = 0; i < baseline.Length; i++) Assert.Equal(baseline[i], candidate[i]);
    }

    [GgmlFact(BackendType.GgmlCuda)]
    public void SingleSlotGdnRegionsPreserveQwen4DecodeAndContinuation()
    {
        const string option = "TS_Q4E_CUDA_GDN_C1_BATCH";
        // The default arithmetic: with the row-invariant steps on (TS_GGML_ROW_INVARIANT_DECODE=1) a decode step takes the
        // GatedDeltaNet kernels its verify windows take, never the fused C1 region, so that region serves nothing to test.
        using IDisposable defaults = RowInvariantGgmlCuda.Off();
        using var env = new NativeEnvScope();
        using IDisposable f32 = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        string path = Fixture();

        float[][] Run(bool fused)
        {
            env.Set(option, fused ? "1" : "0");
            using var model = new Qwen4ExpRuntimeModel(path, BackendType.GgmlCuda);
            var executor = Assert.IsType<GgmlGraphExecutor>(model.GraphExecutorForTests);
            TensorSharp.Runtime.Scheduling.IUnifiedBatchModel unified = model;
            string[] ids = ["c1"];
            unified.EnsureSequenceSlot(ids[0], 64);
            var logits = new float[1][];
            var output = new List<float[]>();
            int position = 0;
            long before = executor.DeltaNetDecodeRegionsServed;
            long packedBefore = executor.PackedDeltaNetDecodeRegionsServed;
            foreach (int[] input in new[] { Prompt }.Concat(Decode.Select(token => new[] { token })))
            {
                Assert.True(unified.TryForwardUnified(ids, [input], [position], logits));
                if (position == 0) Assert.Equal(before, executor.DeltaNetDecodeRegionsServed);
                output.Add((float[])logits[0].Clone());
                position += input.Length;
            }
            Assert.Equal(fused, executor.DeltaNetDecodeRegionsServed > before);
            Assert.Equal(fused, executor.PackedDeltaNetDecodeRegionsServed > packedBefore);
            return output.ToArray();
        }

        float[][] reference = Run(false), candidate = Run(true);
        AssertClose(reference, candidate, 1e-5, "C1 Qwen4 CUDA GDN regions");
        Assert.Equal(reference.Select(row => Array.IndexOf(row, row.Max())),
            candidate.Select(row => Array.IndexOf(row, row.Max())));
    }

    /// <summary>
    /// The one-row decode layouts on ggml_cuda (<see cref="Qwen4ExpCudaDecodeOptions"/>): with the variables unset, a GGUF
    /// whose hyper-connection down and inject rows sit together as Q8_0 binds each pair as one (on by default; <c>=0</c> turns
    /// it off), and a lone sequence's decode keeps the plain DeltaNet ops (the batched regions are opt-in:
    /// TS_Q4E_CUDA_GDN_C1_BATCH=1). The decode answers alike in every arm.
    /// </summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void PackedDecodeLayoutsAreOnByDefaultOnGgmlCudaAndZeroTurnsThemOff()
    {
        // The default arithmetic: the row-invariant steps keep a decode row off the C1 regions (see above).
        using IDisposable defaults = RowInvariantGgmlCuda.Off();
        using var env = new NativeEnvScope();
        using IDisposable f32 = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e-q8-inject.gguf"), indexerTopK: 64, q8HcInject: true);

        (int HcPairs, long C1Regions, float[][] Logits) Run(string? value, string? c1)
        {
            foreach (string name in Qwen4ExpCudaDecodeOptions.DefaultOn) env.Set(name, value);
            env.Set(Qwen4ExpCudaDecodeOptions.GdnC1Batch, c1);
            using var model = new Qwen4ExpRuntimeModel(path, BackendType.GgmlCuda);
            var executor = Assert.IsType<GgmlGraphExecutor>(model.GraphExecutorForTests);
            TensorSharp.Runtime.Scheduling.IUnifiedBatchModel unified = model;
            string[] ids = ["d"];
            unified.EnsureSequenceSlot(ids[0], 64);
            var logits = new float[1][];
            var output = new List<float[]>();
            int position = 0;
            long before = executor.DeltaNetDecodeRegionsServed;
            foreach (int[] input in new[] { Prompt }.Concat(Decode.Select(token => new[] { token })))
            {
                Assert.True(unified.TryForwardUnified(ids, [input], [position], logits));
                output.Add((float[])logits[0].Clone());
                position += input.Length;
            }
            return (model.PackedHyperConnectionPairsForTests, executor.DeltaNetDecodeRegionsServed - before, output.ToArray());
        }

        var byDefault = Run(null, null);
        var off = Run("0", "0");
        var c1 = Run(null, "1");
        Assert.Equal(2 * Qwen4ExpSyntheticModelBuilder.Layers, byDefault.HcPairs);
        Assert.Equal(0L, byDefault.C1Regions);
        Assert.Equal(0, off.HcPairs);
        Assert.Equal(0L, off.C1Regions);
        Assert.Equal(2 * Qwen4ExpSyntheticModelBuilder.Layers, c1.HcPairs);
        Assert.True(c1.C1Regions > 0, "TS_Q4E_CUDA_GDN_C1_BATCH=1: a lone sequence's decode took no batched DeltaNet region.");
        AssertClose(off.Logits, byDefault.Logits, 1e-5, "Qwen4 CUDA decode layouts on by default");
        AssertClose(off.Logits, c1.Logits, 1e-5, "Qwen4 CUDA decode layouts with the C1 regions");
        foreach (var arm in new[] { byDefault, c1 })
            Assert.Equal(off.Logits.Select(row => Array.IndexOf(row, row.Max())),
                arm.Logits.Select(row => Array.IndexOf(row, row.Max())));
    }

    /// <summary>The managed reader of the four variables: 1 is on, 0 is off, unset or empty is the default (on for the
    /// packing layouts, off for the C1 regions), anything else keeps the default (with a one-time warning).</summary>
    [Theory]
    [InlineData(Qwen4ExpCudaDecodeOptions.PackedHcDecode, null, true)]
    [InlineData(Qwen4ExpCudaDecodeOptions.PackedGdnDecode, "", true)]
    [InlineData(Qwen4ExpCudaDecodeOptions.GdnQ5Matvec, "1", true)]
    [InlineData(Qwen4ExpCudaDecodeOptions.PackedHcDecode, "0", false)]
    [InlineData(Qwen4ExpCudaDecodeOptions.PackedHcDecode, "yes", true)]
    [InlineData(Qwen4ExpCudaDecodeOptions.GdnC1Batch, null, false)]
    [InlineData(Qwen4ExpCudaDecodeOptions.GdnC1Batch, "", false)]
    [InlineData(Qwen4ExpCudaDecodeOptions.GdnC1Batch, "1", true)]
    [InlineData(Qwen4ExpCudaDecodeOptions.GdnC1Batch, "0", false)]
    [InlineData(Qwen4ExpCudaDecodeOptions.GdnC1Batch, "yes", false)]
    public void Qwen4CudaDecodeOptionsTakeTheirDefaultsUnlessSet(string name, string? value, bool on)
        => Assert.Equal(on, Qwen4ExpCudaDecodeOptions.Parse(name, value));

    /// <summary>A prompt step whose learned compute per row does not fit the device's room runs in rounds of the rows that do
    /// (the stand-in device: 300 MB free past a run's 128 MB floor, 1 MB a row, so a 600-row chunk goes in 256-row rounds), answering as the step
    /// run whole: the prompt-step allowance from the scratch budget Magnitude derives its step rows from.</summary>
    [Fact]
    public void PromptStepsPastTheDevicesRoomRunInRoundsThatFit()
    {
        using IDisposable f32 = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        string path = Fixture(qsa: false);
        int[] prompt = Enumerable.Range(0, 600).Select(i => 3 + (i * 37) % 240).ToArray();
        float[][] Run(bool narrow, out int narrowed)
        {
            using var model = new Qwen4ExpRuntimeModel(path, BackendType.Cpu);
            if (narrow)
            {
                model.PromptBytesPerRowForTests = 1L << 20;
                model.GraphCacheDeviceMemoryForTests = () => ((128L << 20) + 300L * (1L << 20), 4L << 30);
            }
            TensorSharp.Runtime.Scheduling.IUnifiedBatchModel unified = model;
            unified.EnsureSequenceSlot("p", 1024);
            var logits = new float[1][];
            var output = new List<float[]>();
            Assert.True(unified.TryForwardUnified(["p"], [prompt], [0], logits));
            output.Add((float[])logits[0].Clone());
            int position = prompt.Length;
            foreach (int token in Decode)
            {
                Assert.True(unified.TryForwardUnified(["p"], [new[] { token }], [position++], logits));
                output.Add((float[])logits[0].Clone());
            }
            narrowed = model.PromptStepsNarrowedForRoom;
            return output.ToArray();
        }
        float[][] whole = Run(false, out int wholeNarrowed), rounds = Run(true, out int roundsNarrowed);
        Assert.Equal(0, wholeNarrowed);
        Assert.Equal(1, roundsNarrowed);
        AssertClose(whole, rounds, 1e-4, "prompt rows within the device's room");
        Assert.Equal(whole.Select(row => Array.IndexOf(row, row.Max())), rounds.Select(row => Array.IndexOf(row, row.Max())));
    }

    /// <summary>A prompt step no wider than one that ran whole (as many rows or more, over as many sequences or more) with arenas
    /// the device still has room for runs whole, whatever a row's learned rate says; one whose widest such step's arenas no longer
    /// fit runs in the rate's rounds. The stand-in device of <see cref="PromptStepsPastTheDevicesRoomRunInRoundsThatFit"/>: 1 MB
    /// a row learned (as from four prompts' rounds), 300 MB past the run floor, a 600-row prompt chunk, a 1,024-row step over
    /// four sequences noted as having run beside 400 MB (fits) or 500 MB (does not).</summary>
    [Fact]
    public void PromptStepsNoWiderThanOneThatRanSkipTheRateRounds()
    {
        using IDisposable f32 = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        string path = Fixture(qsa: false);
        int[] prompt = Enumerable.Range(0, 600).Select(i => 3 + (i * 37) % 240).ToArray();
        float[] Run(long? ranBesideBytes, out int narrowed)
        {
            using var model = new Qwen4ExpRuntimeModel(path, BackendType.Cpu);
            model.PromptBytesPerRowForTests = 1L << 20;
            model.GraphCacheDeviceMemoryForTests = () => ((128L << 20) + 300L * (1L << 20), 4L << 30);
            if (ranBesideBytes is long bytes) model.NotePromptStepRanWholeForTests(1024, 4, bytes);
            TensorSharp.Runtime.Scheduling.IUnifiedBatchModel unified = model;
            unified.EnsureSequenceSlot("p", 1024);
            var logits = new float[1][];
            Assert.True(unified.TryForwardUnified(["p"], [prompt], [0], logits));
            narrowed = model.PromptStepsNarrowedForRoom;
            return (float[])logits[0].Clone();
        }
        float[] rate = Run(null, out int rateNarrowed);
        float[] fits = Run(400L << 20, out int fitsNarrowed);
        float[] gone = Run(500L << 20, out int goneNarrowed);
        Assert.Equal(1, rateNarrowed);
        Assert.Equal(0, fitsNarrowed);
        Assert.Equal(1, goneNarrowed);
        Assert.Equal(Array.IndexOf(rate, rate.Max()), Array.IndexOf(fits, fits.Max()));
        Assert.Equal(rate, gone);
    }

    /// <summary>A step over several devices takes the rows each one's room holds by that device's own bytes a row: a device that
    /// computes few of a prompt's rows (DeepSeek V4.1's last layers) does not bound the step by another's rate. The largest rate
    /// holds on every device where a failed step taught it.</summary>
    [Theory]
    [InlineData(new long[] { 3704, 2035 }, new long[] { 2, 0 }, 2, 1852)]        // the second device took nothing a row
    [InlineData(new long[] { 3704, 2035 }, new long[] { 2, 1 }, 2, 1852)]
    [InlineData(new long[] { 3704, 900 }, new long[] { 2, 1 }, 2, 900)]          // the second device is the bound by its own rate
    [InlineData(new long[] { 3704, 2035 }, null, 2, 1017)]                       // which device ran out is not known
    [InlineData(new long[] { 3704, -5 }, new long[] { 2, 1 }, 2, 0)]
    [InlineData(new long[] { 3704 }, null, 2, 1852)]
    public void APromptStepFitsEveryDeviceByItsOwnRate(long[] rooms, long[]? byDevice, long most, long fits)
        => Assert.Equal(fits, StandardDecoderModel.PromptRowsThatFit(rooms, byDevice, most));

    /// <summary>Decode steps on a device inside the room a slot leaves free give the shared prompt arena back (only prompt
    /// steps use it; the next one regrows it), once while it is held, and answer as with it kept; prompt steps keep it.</summary>
    [Fact]
    public void DecodeStepsShortOfRoomGiveThePromptArenaBack()
    {
        using IDisposable f32 = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        string path = Fixture(qsa: false);
        int[] prompt = Enumerable.Range(0, 300).Select(i => 3 + (i * 37) % 240).ToArray();
        float[][] Run(bool shortOfRoom, out int released)
        {
            using var model = new Qwen4ExpRuntimeModel(path, BackendType.Cpu);
            long arena = 1L << 30;
            if (shortOfRoom)
            {
                // 100 MB free of 4 GB: inside a slot's 512 MB headroom; the arena is held until it is released.
                model.GraphCacheDeviceMemoryForTests = () => (100L << 20, 4L << 30);
                model.PromptArenaBytesForTests = () => arena;
            }
            TensorSharp.Runtime.Scheduling.IUnifiedBatchModel unified = model;
            unified.EnsureSequenceSlot("p", 1024);
            var logits = new float[1][];
            var output = new List<float[]>();
            Assert.True(unified.TryForwardUnified(["p"], [prompt], [0], logits));
            Assert.Equal(0, model.PromptArenasReleasedForDecode);
            output.Add((float[])logits[0].Clone());
            int position = prompt.Length;
            foreach (int token in Decode)
            {
                Assert.True(unified.TryForwardUnified(["p"], [new[] { token }], [position++], logits));
                if (model.PromptArenasReleasedForDecode > 0) arena = 0;
                output.Add((float[])logits[0].Clone());
            }
            released = model.PromptArenasReleasedForDecode;
            return output.ToArray();
        }
        float[][] kept = Run(false, out int keptReleases), given = Run(true, out int givenReleases);
        Assert.Equal(0, keptReleases);
        Assert.Equal(1, givenReleases);
        AssertClose(kept, given, 1e-5, "prompt arena released for decode");
    }

    [GgmlFact(BackendType.GgmlCuda)]
    public void RaggedShortGdnPrefillRetainsSequenceStatesOnCuda()
        => AssertRaggedShortGdnPrefill(BackendType.GgmlCuda, expectServed: true);

    [GgmlFact(BackendType.GgmlCuda)]
    public void Qwen35UsesTheSharedRaggedShortGdnPrefillOnCuda()
        => AssertRaggedShortGdnPrefill(BackendType.GgmlCuda, expectServed: true, qwen35: true);

    [GgmlFact(BackendType.GgmlCpu)]
    public void RaggedShortGdnPrefillFallbackRetainsSequenceStatesOnCpu()
        => AssertRaggedShortGdnPrefill(BackendType.GgmlCpu, expectServed: false);

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    [InlineData(false, true)]
    public void PackedRaggedGdnPrefillMatchesSplitProjectionAndContinuationOnCuda(bool q8Gates, bool flat)
    {
        using IDisposable f32 = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e-packed-prefill.gguf"), indexerTopK: 64,
            recurrentGateType: q8Gates ? SyntheticGguf.GgmlType.Q8_0 : SyntheticGguf.GgmlType.F32);
        int[][] counts =
        [
            [26, 63, 29, 41, 57, 48, 38, 36, 52, 58, 40, 44, 49, 33, 50, 26],
            [67, 30, 54, 33, 43, 27, 36, 64, 31, 58, 26, 53, 40, 39, 59, 30],
            [1, 63, 29, 41, 57, 48, 38, 36, 52, 58, 40, 44, 49, 33, 50, 26],
            Enumerable.Repeat(1, 16).ToArray(),
        ];

        float[][] Run(bool pack)
        {
            using var model = new Qwen4ExpRuntimeModel(path, BackendType.GgmlCuda)
            {
                CudaGdnPrefillForTests = true,
                CudaGdnPrefillNormForTests = flat,
                CudaGdnPackedRaggedPrefillForTests = pack,
            };
            var executor = Assert.IsType<GgmlGraphExecutor>(model.GraphExecutorForTests);
            // Set both CUDA convolution flags to exercise packing on this model; without them the test checks fallback.
            bool packedAvailable = pack && q8Gates && executor.Capabilities.PrefillCausalConvSilu
                && executor.Capabilities.PrefillCausalConvL2Norm;
            TensorSharp.Runtime.Scheduling.IUnifiedBatchModel unified = model;
            string[] ids = Enumerable.Range(0, 16).Select(s => $"slot-{s}").ToArray();
            foreach (string id in ids) unified.EnsureSequenceSlot(id, 256);
            var logits = new float[ids.Length][];
            var starts = new int[ids.Length];
            var output = new List<float[]>();
            for (int step = 0; step < counts.Length; step++)
            {
                int[][] tokens = counts[step].Select((count, slot) => Enumerable.Range(0, count)
                    .Select(i => 3 + (i * 19 + slot * 13 + starts[slot] * 29) % 240).ToArray()).ToArray();
                long scanned = executor.DeltaNetPrefillRegionsServed;
                int packed = model.PackedRaggedPrefillLayersForTests;
                Assert.True(unified.TryForwardUnified(ids, tokens, starts, logits));
                Assert.Equal(step is 0 or 2, executor.DeltaNetPrefillRegionsServed > scanned);
                Assert.Equal(packedAvailable && step < 2, model.PackedRaggedPrefillLayersForTests > packed);
                output.AddRange(logits.Select(row => (float[])row.Clone()));
                for (int s = 0; s < starts.Length; s++) starts[s] += counts[step][s];
            }
            return output.ToArray();
        }

        float[][] reference = Run(pack: false), packed = Run(pack: true);
        // A different product tile can change the FP32 sum and a later layer's activation quantization.
        AssertClose(reference, packed, 3e-3, "C16 packed Qwen4 prefill and continuation");
        Assert.Equal(reference.Select(row => Array.IndexOf(row, row.Max())), packed.Select(row => Array.IndexOf(row, row.Max())));
    }

    private void AssertRaggedShortGdnPrefill(BackendType backend, bool expectServed, bool qwen35 = false)
    {
        using IDisposable f32 = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        string path = qwen35
            ? new Qwen35DenseSyntheticModelBuilder { Layers = 4, UntiedOutput = true, SsmVHeads = 4 }
                .Write(Path.Combine(_dir, "qwen35-prefill.gguf"))
            : Fixture();
        int[][] counts =
        {
            new[] { 9, 14, 7, 12, 19 },
            new[] { 1, 12, 3, 5, 17 },
            new[] { 1, 1, 1, 1, 1 },
            new[] { 64, 4, 3, 1, 7 },
            new[] { 1, 1, 1, 1, 1 },
        };
        float[][] Run(bool batched, bool flat = false)
        {
            using Qwen35RuntimeModel model = qwen35 ? new Qwen35RuntimeModel(path, backend) : new Qwen4ExpRuntimeModel(path, backend);
            model.CudaGdnPrefillForTests = batched;
            model.CudaGdnPrefillNormForTests = flat;
            var executor = Assert.IsType<GgmlGraphExecutor>(model.GraphExecutorForTests);
            var unified = (TensorSharp.Runtime.Scheduling.IUnifiedBatchModel)model;
            string[] ids = Enumerable.Range(0, counts[0].Length).Select(i => $"slot-{i}").ToArray();
            foreach (string id in ids) unified.EnsureSequenceSlot(id, 128);
            var logits = new float[ids.Length][];
            var starts = new int[ids.Length];
            var rows = new List<float[]>();
            for (int step = 0; step < counts.Length; step++)
            {
                int[][] tokens = counts[step].Select((count, slot) => Enumerable.Range(0, count)
                    .Select(i => 3 + (i * 19 + slot * 13 + starts[slot] * 29) % 240).ToArray()).ToArray();
                long before = executor.DeltaNetPrefillRegionsServed;
                Assert.True(unified.TryForwardUnified(ids, tokens, starts, logits));
                long served = executor.DeltaNetPrefillRegionsServed - before;
                if (batched && expectServed && step < 2) Assert.True(served > 0, $"prompt step {step} bypassed the batched GDN region");
                else Assert.Equal(0, served);
                rows.AddRange(logits.Select(row => (float[])row.Clone()));
                for (int s = 0; s < starts.Length; s++) starts[s] += counts[step][s];
            }
            return rows.ToArray();
        }

        float[][] reference = Run(batched: false);
        AssertClose(reference, Run(batched: true), 1e-6, $"{backend} ragged GDN prefill and continuation");
        AssertClose(reference, Run(batched: true, flat: true), 1e-6, $"{backend} flat GDN prefill and continuation");
    }

    /// <summary>Rows the deleted Qwen4ExpModel produced on these fixtures (Fixtures/Qwen4ExpLegacy).</summary>
    private static float[][] LegacyGolden(string name)
    {
        using Stream stream = typeof(Qwen4ExpRuntimeTests).Assembly.GetManifestResourceStream(
            $"InferenceWeb.Tests.Fixtures.Qwen4ExpLegacy.{name}.json") ?? throw new FileNotFoundException(name);
        return System.Text.Json.JsonSerializer.Deserialize<float[][]>(stream)!;
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void RuntimeMatchesQwen4ExpModelOnTheManagedCpu(bool chunkedPrompt)
    {
        string path = Fixture(qsa: false);
        float[][] expected = LegacyGolden(chunkedPrompt ? "script_chunked_cpu" : "script_cpu");
        float[][] actual = Run(() => new Qwen4ExpRuntimeModel(path, BackendType.Cpu), chunkedPrompt);
        // The managed executor runs the recurrent mixer's regions as fused host kernels (ManagedGraphExecutor), whose
        // results stay within 2.4e-7 of the region's own ops but round differently; through this fixture's routing
        // (16 random experts, top 4) that moves one prompt by ~3.3e-3 on arm64. A chunked prompt's managed products
        // pick their kernels by row count, so either model moves by ~5e-3 against its own unchunked run
        // (Qwen4ExpModel: 4.7e-3 measured), and x64's products differ by 6.4e-3 in one prompt (Linux).
        AssertClose(expected, actual, 1e-2, "managed cpu");
    }

    /// <summary>MLX (F16 attention over F16 caches, MLX's own kernels) against Qwen4ExpModel's managed run.</summary>
    [MlxTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void RuntimeOnMlxMatchesQwen4ExpModel(bool chunkedPrompt)
    {
        string path = Fixture(qsa: false);
        float[][] expected = LegacyGolden(chunkedPrompt ? "script_chunked_cpu" : "script_cpu");
        float[][] actual = Run(() => new Qwen4ExpRuntimeModel(path, BackendType.Mlx), chunkedPrompt);
        AssertClose(expected, actual, 2e-2, "mlx");
    }

    /// <summary>Where each row reads its own experts (64 routed, 4 a row), each concurrent sequence keeps a window of
    /// at least two rows. A lone sequence, and a pool a few rows read whole (16 routed, 4 a row), keep the whole window.</summary>
    [Fact]
    public void BatchedVerifyWindowsKeepOneProposalPerSequenceAtHigherConcurrency()
    {
        string wide = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e-64x4.gguf"), qsa: false, expertCount: 64, expertUsedCount: 4);
        string small = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e-16x4.gguf"), qsa: false);
        int whole;
        using (var model = new Qwen4ExpRuntimeModel(small, BackendType.Cpu))
        {
            var batched = (TensorSharp.Runtime.Speculative.IBatchedSpeculativeTarget)model;
            whole = batched.BatchedSpecWindow(1);
            Assert.True(whole >= 4, $"a lone sequence's window is {whole} rows");
            Assert.Equal(whole, batched.BatchedSpecWindow(4));
        }
        using (var model = new Qwen4ExpRuntimeModel(wide, BackendType.Cpu))
        {
            var batched = (TensorSharp.Runtime.Speculative.IBatchedSpeculativeTarget)model;
            Assert.Equal(whole, batched.BatchedSpecWindow(1));
            Assert.Equal(3, batched.BatchedSpecWindow(2));
            Assert.Equal(2, batched.BatchedSpecWindow(3));
            Assert.Equal(2, batched.BatchedSpecWindow(4));
            Assert.Equal(2, batched.BatchedSpecWindow(8));
            Assert.Equal(2, batched.BatchedSpecWindow(16));
        }
    }

    /// <summary>The wide budget needs all three: an Apple GPU before the M5 commits windows on its delta-net kernels, but reads their
    /// rows' experts without a kernel for few rows.</summary>
    [Theory]
    [InlineData(true, false, 16, 64)]
    [InlineData(true, false, 0, 6)]
    [InlineData(false, false, 16, 6)]
    [InlineData(true, true, 16, 6)]
    public void AVerifysRowBudgetIsWideOnlyOnTheStepKernels(bool commitsDirectly, bool expertsFromHost, int expertRows, int budget)
        => Assert.Equal(budget, Qwen4ExpRuntimeModel.VerifyRowBudget(commitsDirectly, expertsFromHost, expertRows));

    /// <summary>Where the windows leave their states to the commit and the experts have kernels for a step's rows (ggml_metal on an M5),
    /// several sequences share 64 rows, no sequence more than a verify takes. Six, as on the other backends, where the experts are
    /// read from the host.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    public void BatchedVerifyWindowsAreWideOnTheStepKernels()
    {
        string wide = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e-64x4.gguf"), qsa: false, expertCount: 64, expertUsedCount: 4);
        using (var model = new Qwen4ExpRuntimeModel(wide, BackendType.GgmlMetal))
        {
            var batched = (TensorSharp.Runtime.Speculative.IBatchedSpeculativeTarget)model;
            int whole = batched.BatchedSpecWindow(1);
            Assert.Equal((whole, whole, whole), (batched.BatchedSpecWindow(2), batched.BatchedSpecWindow(3), batched.BatchedSpecWindow(4)));
            Assert.Equal((8, 4, 2), (batched.BatchedSpecWindow(8), batched.BatchedSpecWindow(16), batched.BatchedSpecWindow(40)));
        }
        using (MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests())
        using (var model = new Qwen4ExpRuntimeModel(wide, BackendType.GgmlMetal))
        {
            var batched = (TensorSharp.Runtime.Speculative.IBatchedSpeculativeTarget)model;
            Assert.Equal((3, 2, 2), (batched.BatchedSpecWindow(2), batched.BatchedSpecWindow(3), batched.BatchedSpecWindow(8)));
        }
    }

    /// <summary>TS_Q4E_HC_Q8=1 on the shared runtime: the BF16 hyper-connection matrices become Q8_0 at load for every
    /// backend (the managed CPU here), and the answers stay within Q8_0's rounding of the BF16 read.</summary>
    [Fact]
    public void HyperConnectionsReadAsQ8_0StayCloseToBf16()
    {
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e-hc-bf16.gguf"), indexerTopK: 64, qsa: false,
            projectionType: SyntheticGguf.GgmlType.BF16);
        float[][] bf16 = Run(() => new Qwen4ExpRuntimeModel(path, BackendType.Cpu), chunkedPrompt: false);
        float[][] q8;
        using (Qwen4ExpFormat.HcQ8ForCurrentFlowInTests(true))
        {
            q8 = Run(() =>
            {
                var model = new Qwen4ExpRuntimeModel(path, BackendType.Cpu);
                Assert.Equal(WeightRequant.GgmlTypeQ8_0, model.QuantizedWeightTypeForTests("output_hc_down.weight"));
                Assert.Equal(WeightRequant.GgmlTypeQ8_0, model.QuantizedWeightTypeForTests("blk.0.hc_ffn_up.weight"));
                return model;
            }, chunkedPrompt: false);
        }
        double[] errors = RowErrors(bf16, q8);
        Assert.True(errors.Max() > 0, "the Q8_0 read changed nothing: the matrices stayed BF16");
        AssertClose(bf16, q8, 2e-2, "hc q8_0 vs bf16");
    }

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData(false)]
    [InlineData(true)]
    public void RuntimeMatchesQwen4ExpModelOnGgmlCpu(bool chunkedPrompt) => MatchesOnGgml(BackendType.GgmlCpu, chunkedPrompt);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(false)]
    [InlineData(true)]
    public void RuntimeMatchesQwen4ExpModelOnGgmlMetal(bool chunkedPrompt) => MatchesOnGgml(BackendType.GgmlMetal, chunkedPrompt);

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(false)]
    [InlineData(true)]
    public void RuntimeMatchesQwen4ExpModelOnGgmlCuda(bool chunkedPrompt) => MatchesOnGgml(BackendType.GgmlCuda, chunkedPrompt);

    /// <summary>Qwen4ExpModel's token-span graphs on ggml_cpu (QSA layers dense below the budget) against the runtime.</summary>
    /// <summary>The direct-CUDA tensor executor (the device top-k, gathers and conversions; QSA dense within the budget)
    /// against Qwen4ExpModel's goldens.</summary>
    [CudaTheory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void RuntimeOnDirectCudaMatchesQwen4ExpModel(bool chunkedPrompt, bool qsa)
    {
        if (qsa)
        {
            MatchesOnGgml(BackendType.Cuda, chunkedPrompt);
            return;
        }
        string path = Fixture(qsa: false);
        float[][] expected = LegacyGolden(chunkedPrompt ? "script_chunked_cpu" : "script_cpu");
        float[][] actual = Run(() => new Qwen4ExpRuntimeModel(path, BackendType.Cuda), chunkedPrompt);
        AssertClose(expected, actual, 2e-2, "cuda");
    }

    private void MatchesOnGgml(BackendType backend, bool chunkedPrompt)
    {
        string path = Fixture();
        float[][] expected = LegacyGolden(chunkedPrompt ? "script_qsa_chunked_ggmlcpu" : "script_qsa_ggmlcpu");
        float[][] actual = Run(() => new Qwen4ExpRuntimeModel(path, backend), chunkedPrompt);
        AssertClose(expected, actual, 2e-2, backend.ToString());
    }

    // ---- the prefix cache: every reuse continues as a cold run of the same tokens

    /// <summary>The prefix-cache contract script (every capture, clone, donation, truncation and primary conversion
    /// compared token for token with a cold run of the same tokens) on the runtime's qwen4exp: the slot's copies carry
    /// the PLE layer's conv and n-gram histories and the QSA indexer cache, with QSA dense and selecting past a top-k of
    /// 8 (Qwen4ExpModel's holders were held to this by Qwen4ExpRetainedCacheTests). The accelerators run the selecting
    /// fixture only through SparseQsaMatches: a prompt chunked where the script splits it (34 + 9 cells) picks a near-tied
    /// block differently from one forward on Metal (1.6e-2 at the next row, with or without any reuse; exact on the CPU
    /// backends), and this fixture's top two logits tie to 1e-4, so a greedy comparison would flip.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void PrefixCacheReuseContinuesAsColdRunsOnTheManagedCpu(bool selecting) => PrefixCacheConformance(BackendType.Cpu, selecting);

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData(false)]
    [InlineData(true)]
    public void PrefixCacheReuseContinuesAsColdRunsOnGgmlCpu(bool selecting) => PrefixCacheConformance(BackendType.GgmlCpu, selecting);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(false)]
    public void PrefixCacheReuseContinuesAsColdRunsOnGgmlMetal(bool selecting) => PrefixCacheConformance(BackendType.GgmlMetal, selecting);

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(false)]
    public void PrefixCacheReuseContinuesAsColdRunsOnGgmlCuda(bool selecting) => PrefixCacheConformance(BackendType.GgmlCuda, selecting);

    private void PrefixCacheConformance(BackendType backend, bool selecting)
    {
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, $"q4e-prefix-{selecting}.gguf"), indexerTopK: selecting ? 8 : 64, qsa: true);
        using var model = new Qwen4ExpRuntimeModel(path, backend);
        model.AttachPrefixCache(new InferenceWeb.Tests.PrefixCache.Fakes.RecordingPayloadSink());
        // An EOS inside the shared prefix cuts the n-gram context after it; 34 + 9 cells cross a top-k of 8.
        int[] shared = Enumerable.Range(0, 34).Select(i => i == 20 ? 255 : 3 + (i * 37) % 240).ToArray();
        int[] suffix = Enumerable.Range(0, 9).Select(i => 7 + (i * 53) % 230).ToArray();
        var report = InferenceWeb.Tests.PrefixCache.PrefixCacheConformanceScript.Run(new InferenceWeb.Tests.PrefixCache.ConformanceSubject
        {
            Name = $"qwen4exp {backend}{(selecting ? " selecting" : "")}",
            Model = model,
            SharedPrefix = shared,
            Suffix = suffix,
            DecodeTokens = 8,
            DonateAfter = 3,
            RewindTokens = 4,
            // A graph leaves a slot's rows and recurrent state on the device until a sync.
            ExpectDirtyDonations = backend != BackendType.Cpu,
        });
        Assert.Contains("capture", report.Ran);
        Assert.Contains("clone x2", report.Ran);
        Assert.Contains("donate/return/donate", report.Ran);
        Assert.Contains("settle then clone", report.Ran);
        Assert.Contains("primary conversion", report.Ran);
    }

    // ---- QSA past its dense budget: the block selection

    /// <summary>How a sparse QSA run reaches its sparse rows.</summary>
    public enum QsaRun
    {
        /// <summary>A 40-token prompt in one step, then 12 decode steps.</summary>
        Whole,
        /// <summary>The same prompt in two steps (23 tokens, then 17 continuing at 23).</summary>
        Chunked,
        /// <summary>A 6-token prompt, then 18 decode steps: the first 5 attend densely, the rest select.</summary>
        Crossing,
    }

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData(QsaRun.Whole)]
    [InlineData(QsaRun.Chunked)]
    [InlineData(QsaRun.Crossing)]
    public void SparseQsaOnGgmlCpuMatchesTheManagedSelection(QsaRun run) => SparseQsaMatches(BackendType.GgmlCpu, run);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(QsaRun.Whole)]
    [InlineData(QsaRun.Chunked)]
    [InlineData(QsaRun.Crossing)]
    public void SparseQsaOnGgmlMetalMatchesTheManagedSelection(QsaRun run) => SparseQsaMatches(BackendType.GgmlMetal, run);

    [MlxTheory]
    [InlineData(QsaRun.Whole)]
    [InlineData(QsaRun.Chunked)]
    [InlineData(QsaRun.Crossing)]
    public void SparseQsaOnMlxMatchesTheManagedSelection(QsaRun run) => SparseQsaMatches(BackendType.Mlx, run);

    /// <summary>
    /// A top-k of 8 cells keeps QSA dense up to 11 cells; past them a row attends only its top two blocks and its
    /// incomplete tail. ggml's lightning indexer and top-k mask (the GGML lowering) select what the interpreter's
    /// host ops do on the managed CPU. Qwen4ExpModel is no reference here: its native selection keeps
    /// <c>top_k + ratio - 1</c> single cells (llama.cpp before #29751), which takes part of a third block where a
    /// row's tail is short; the runtime keeps whole blocks plus the tail, as llama.cpp does since. The backends
    /// agree to under 9e-3 per row where they pick the same blocks; one block more (a top-k of 12) moves rows by
    /// 2.1e-2 or more and dense attention by 3.4e-2 or more, so the tolerance tells a wrong pick from rounding (one
    /// near-tied pick a run aside), and the dense run shows the selection engages (and, decoding across the
    /// budget, that the rows within it are dense).
    /// </summary>
    private void SparseQsaMatches(BackendType backend, QsaRun run)
    {
        const double tolerance = 1.5e-2;
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e-sparse.gguf"), indexerTopK: 8, qsa: true);
        string densePath = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e-dense.gguf"), indexerTopK: 64, qsa: true);
        int[] prompt = Enumerable.Range(0, run == QsaRun.Crossing ? 6 : 40).Select(i => 3 + (i * 37) % 240).ToArray();
        int[] decode = Enumerable.Range(0, run == QsaRun.Crossing ? 18 : 12).Select(i => 5 + (i * 11) % 200).ToArray();
        float[][] Rows(Func<ModelBase> create)
        {
            using ModelBase model = create();
            model.ResetKVCache();
            var rows = new List<float[]>();
            if (run == QsaRun.Chunked)
            {
                model.ForwardRefill(prompt[..23]);
                rows.Add((float[])model.Forward(prompt[23..]).Clone());
            }
            else
            {
                rows.Add((float[])model.ForwardRefill(prompt).Clone());
            }
            foreach (int token in decode)
                rows.Add((float[])model.Forward(new[] { token }).Clone());
            return rows.ToArray();
        }
        float[][] expected = Rows(() => new Qwen4ExpRuntimeModel(path, BackendType.Cpu));
        float[][] actual = Rows(() => new Qwen4ExpRuntimeModel(path, backend));
        // The selection is discrete: where two blocks score within rounding of the cutoff, the backends may keep
        // different ones (the interpreter sums in double, ggml in float; ggml_cpu on x64 flipped one row of the
        // crossing run, 2.85e-2, and on linux-arm64 two of its 19 rows, 1.60e-2 and 2.77e-2). Up to a tenth of a run's
        // rows, rounded up, may sit past the tolerance, each within a block's worth (one block more moves a row by
        // 2.1e-2 to 3.6e-2); a wrong selection moves most rows.
        double[] errors = RowErrors(expected, actual);
        Assert.True(errors.Count(e => e >= tolerance) <= (errors.Length + 9) / 10 && errors.All(e => e < 5e-2),
            $"{backend} sparse qsa ({run}) relL2 per row: {string.Join(", ", errors.Select(e => e.ToString("E2")))}");
        double[] fromDense = RowErrors(expected, Rows(() => new Qwen4ExpRuntimeModel(densePath, BackendType.Cpu)));
        string detail = string.Join(", ", fromDense.Select(e => e.ToString("E2")));
        if (run == QsaRun.Crossing)
        {
            // Row r ends at position 5 + r: rows 0..5 hold at most 11 cells.
            Assert.True(fromDense.Take(6).All(e => e < 1e-6), $"rows within the budget are not dense: {detail}");
            Assert.True(fromDense.Skip(6).Max() > tolerance, $"the selection barely moves the rows past the budget: {detail}");
        }
        else
        {
            Assert.True(fromDense.All(e => e > tolerance), $"the selection barely moves the rows: {detail}");
        }
    }

    /// <summary>
    /// A selecting step's selection and attention on direct CUDA as one region (GraphFusion.QsaAttention: the indexer's
    /// scores against the pooled keys where the cache holds them, each row's cells listed on the device, the attention over
    /// them) and every step's indexer keys as another (GraphFusion.QsaKeys) against the regions' ops on the same executor (a
    /// top-k of 8: dense up to 11 cells, two blocks and the tail past them). Rows that run the flash kernel over the listed
    /// cells - decode steps (recorded and replayed) and chunks of up to 8 rows crossing the budget - answer bit for bit. A
    /// 40-row prompt past the budget in one step runs the tensor-core attention over its cells (F16 products, where the ops
    /// widened the window to F32 under the mask), so its rows and the decode rows over its cache stay within the sparse runs'
    /// 1.5e-2, with SparseQsaMatches' allowance for a near-tied block that flips at the second QSA layer (its input moved by
    /// the first one's rounding).
    /// </summary>
    [CudaTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void QsaRegionOnDirectCudaAnswersAsItsOps(bool widePrompt)
    {
        using IDisposable dtype = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e-region.gguf"), indexerTopK: 8, qsa: true);
        var region = QsaRegionRun(path, widePrompt, attentionOps: false, keysOps: false);
        var ops = QsaRegionRun(path, widePrompt, attentionOps: true, keysOps: true);
        Assert.True(region.Attention > 0, "no selecting step ran as the region");
        Assert.True(region.Keys > 0, "no step wrote its keys as the region");
        Assert.Equal(0, ops.Attention);
        Assert.Equal(0, ops.Keys);
        Assert.True(region.Replays > 0, "the decode steps did not replay");
        if (!widePrompt)
        {
            AssertSameBits(ops.Rows, region.Rows, "the ops");
            return;
        }
        const double tolerance = 1.5e-2;
        double[] errors = RowErrors(ops.Rows, region.Rows);
        Assert.True(errors.Count(e => e >= tolerance) <= (errors.Length + 9) / 10 && errors.All(e => e < 5e-2),
            $"qsa region vs ops relL2 per row: {string.Join(", ", errors.Select(e => e.ToString("E2")))}");
    }

    /// <summary>
    /// A block-quantized cache on direct CUDA (docs/models/qwen38-flash-next.md, "Q8_0 KV cache on the direct engine"; USAGE.md's
    /// <c>--kv-cache-dtype</c>). The QSA layers' indexer keys, selection and sparse attention read F16 caches only on the CUDA
    /// executor, its graphs take no q4_0 cache at all, and qwen4exp runs only as whole-forward graphs (no per-op path), so a
    /// model with QSA layers over q8_0, and any over q4_0, fails its first step, naming the cache, rather than running a path
    /// nobody measured. Without QSA layers the plain attention takes a q8_0 cache on the executor's flash kernels: every step a
    /// graph, none on the generic path.
    /// </summary>
    [CudaTheory(TensorCoreModule = "tensorsharp_flash_prefill")]
    [InlineData("q8_0", true, "KV dtype Q8_0 with qwen4exp's attention routes on this backend's executor")]
    [InlineData("q8_0", false, null)]
    [InlineData("q4_0", false, "KV dtype Q4_0 on this backend's executor")]
    public void ABlockCacheOnDirectCudaRunsOnlyAsQ8WithoutQsaLayers(string kvDtype, bool qsa, string? refusal)
    {
        Assert.True(KvCacheDtypeConfig.TryParse(kvDtype, out KvCacheDtype kv));
        using IDisposable dtype = KvCacheDtypeConfig.ForCurrentFlowInTests(kv);
        string path = Fixture(qsa);
        using var model = new Qwen4ExpRuntimeModel(path, BackendType.Cuda);
        model.ResetKVCache();
        Assert.Equal(kv, model.KvCacheDtype);
        if (refusal != null)
        {
            var refused = Assert.Throws<NotSupportedException>(() => model.ForwardRefill(Prompt));
            Assert.Contains("runs only as graphs", refused.Message);
            Assert.Contains(refusal, refused.Message);
            Assert.Equal(0, model.GraphRuns);
            return;
        }
        model.ForwardRefill(Prompt);
        int prompt = model.GraphRuns;
        foreach (int token in Decode)
            model.Forward(new[] { token });
        var executor = Assert.IsType<TensorSharp.Cuda.CudaGraphExecutor>(model.GraphExecutorForTests);
        Assert.Null(model.GraphRefusalForTests);
        Assert.True(prompt >= 1, "the prompt ran no graph");
        Assert.Equal(Decode.Length, model.GraphRuns - prompt);
        Assert.Equal(0, executor.Q8GenericAttentions);
    }

    /// <summary>
    /// Every step's indexer keys on direct CUDA as one kernel (GraphFusion.QsaKeys: each row's raw key written, a block its
    /// rows complete pooled with the ops' sum, norm and rotary) against their ops, the attention region on in both runs: the
    /// kernel leaves the cache the ops' bytes, so every row - the 40-row prompt's included, and the decode steps after it
    /// (recorded and replayed: rows that complete a block and rows whose ops pool the last one again) - answers bit for bit.
    /// </summary>
    [CudaTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void QsaKeysRegionOnDirectCudaAnswersAsItsOps(bool widePrompt)
    {
        using IDisposable dtype = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e-keys.gguf"), indexerTopK: 8, qsa: true);
        var region = QsaRegionRun(path, widePrompt, attentionOps: false, keysOps: false);
        var ops = QsaRegionRun(path, widePrompt, attentionOps: false, keysOps: true);
        Assert.True(region.Keys > 0, "no step wrote its keys as the region");
        Assert.Equal(0, ops.Keys);
        Assert.True(region.Replays > 0 && ops.Replays > 0, "the decode steps did not replay");
        AssertSameBits(ops.Rows, region.Rows, "the keys' ops");
    }

    /// <summary>
    /// Every step's query/key prep and K/V cache writes on direct CUDA as one kernel (GraphFusion.AttentionPrep: the queries read
    /// where the gated projection put them, the norms, the rotaries and the cache writes with the ops' arithmetic) against their
    /// ops, the QSA regions on in both runs: the kernel leaves the queries and the caches the ops' bits, so every row - the chunks
    /// of 3 to 8 rows dense and across the budget, a 40-row prompt past the budget (its queries read as rows by the QSA region),
    /// and the decode steps (recorded and replayed) after them - answers bit for bit, with QSA layers and with plain attention
    /// layers (whose 40-row prompt hands its queries to the attention head by head).
    /// </summary>
    [CudaTheory]
    [InlineData(false, true)]
    [InlineData(true, true)]
    [InlineData(false, false)]
    public void AttentionPrepRegionOnDirectCudaAnswersAsItsOps(bool widePrompt, bool qsa)
    {
        using IDisposable dtype = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, $"q4e-prep-{qsa}.gguf"), indexerTopK: 8, qsa: qsa);
        var region = QsaRegionRun(path, widePrompt, attentionOps: false, keysOps: false);
        var ops = QsaRegionRun(path, widePrompt, attentionOps: false, keysOps: false, prepOps: true);
        Assert.True(region.Prep > 0, "no step ran its attention prep as the region");
        Assert.Equal(0, ops.Prep);
        Assert.True(region.Replays > 0 && ops.Replays > 0, "the decode steps did not replay");
        AssertSameBits(ops.Rows, region.Rows, "the attention prep's ops");
    }

    /// <summary>A QSA run on direct CUDA (a prompt, then chunks of up to 8 rows or a 40-row prompt, then 12 decode steps)
    /// with any region's ops: its rows, the regions run and the decode steps replayed.</summary>
    private static (float[][] Rows, long Attention, long Keys, int Replays, long Prep) QsaRegionRun(string path, bool widePrompt, bool attentionOps,
        bool keysOps, bool prepOps = false)
    {
        int[] tokens = Enumerable.Range(0, 64).Select(i => 3 + (i * 37) % 240).ToArray();
        using var model = new Qwen4ExpRuntimeModel(path, BackendType.Cuda);
        model.QsaRegionDisabledForTests = attentionOps;
        model.QsaKeysRegionDisabledForTests = keysOps;
        model.AttentionPrepRegionDisabledForTests = prepOps;
        model.ResetKVCache();
        var rows = new List<float[]>();
        int at = widePrompt ? 40 : 6;
        rows.Add((float[])model.ForwardRefill(tokens[..at]).Clone());
        if (!widePrompt)
        {
            // 6 + 3 cells stay dense; the next chunks select (their first rows dense, the rest sparse).
            foreach (int n in new[] { 3, 3, 5, 8 })
            {
                rows.Add((float[])model.Forward(tokens[at..(at + n)]).Clone());
                at += n;
            }
        }
        for (int i = 0; i < 12; i++)
            rows.Add((float[])model.Forward(new[] { tokens[at + i] }).Clone());
        var executor = Assert.IsType<TensorSharp.Cuda.CudaGraphExecutor>(model.GraphExecutorForTests);
        return (rows.ToArray(), executor.QsaAttentionRegions, executor.QsaKeysRegions, model.GraphReplays, executor.AttentionPrepRegions);
    }

    private static void AssertSameBits(float[][] expected, float[][] actual, string label)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(expected[i].Select(BitConverter.SingleToInt32Bits).SequenceEqual(actual[i].Select(BitConverter.SingleToInt32Bits)),
                $"row {i}: {RowErrors(new[] { expected[i] }, new[] { actual[i] })[0]:E2} from {label}");
    }

    // ---- QSA past its budget over media positions

    /// <summary>
    /// The block selection with rotary positions that are not the KV index (media spans and the text after them): a
    /// block's pooled key turns at its first cell's recorded position and a row's indexer query at its own. Rotary scores
    /// depend only on relative positions, so a text prompt fed at every position plus 7 (a position table, then the slot's
    /// delta) answers as the plain prompt, through the selection (a top-k of 8 over a 40-token prompt and decode steps).
    /// Qwen4ExpModel kept a position history for this; the runtime refused the selection once any position moved. The
    /// rotations at other absolute angles round differently and this fixture's routing (16 random experts, top 4)
    /// amplifies that: without QSA layers the same shift moves the rows by 4-6e-3 on the managed CPU (a table at the
    /// plain positions answers bit for bit), and a selection misread by the shift would move them by 2e-2 or more.
    /// </summary>
    [Theory]
    [InlineData(BackendType.Cpu)]
    public void ShiftedPositionsSelectAsThePlainPrompt(BackendType backend) => ShiftedPositions(backend, 1e-2);

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData(BackendType.GgmlCpu)]
    public void ShiftedPositionsSelectAsThePlainPromptOnGgmlCpu(BackendType backend) => ShiftedPositions(backend, 1.5e-2);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(BackendType.GgmlMetal)]
    public void ShiftedPositionsSelectAsThePlainPromptOnGgmlMetal(BackendType backend) => ShiftedPositions(backend, 1.5e-2);

    private void ShiftedPositions(BackendType backend, double tolerance)
    {
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e-shift.gguf"), indexerTopK: 8, qsa: true);
        int[] prompt = Enumerable.Range(0, 40).Select(i => 3 + (i * 37) % 240).ToArray();
        int[] decode = Enumerable.Range(0, 10).Select(i => 5 + (i * 11) % 200).ToArray();
        float[][] plain = PositionedRun(() => new Qwen4ExpRuntimeModel(path, backend), prompt, decode, null);
        float[][] shifted = PositionedRun(() => new Qwen4ExpRuntimeModel(path, backend), prompt, decode, i => (i + 7, i + 7, i + 7));
        AssertClose(plain, shifted, tolerance, $"{backend} shifted positions");
    }

    /// <summary>An image-like span (a 2 x 4 grid at one temporal position, then text continuing past it) through the
    /// selection: the GGML backends' multi-axis rotary of the pooled keys and queries answers as the managed CPU's.</summary>
    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData(BackendType.GgmlCpu)]
    public void MediaPositionsSelectAsTheManagedCpuOnGgmlCpu(BackendType backend) => MediaPositions(backend);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(BackendType.GgmlMetal)]
    public void MediaPositionsSelectAsTheManagedCpuOnGgmlMetal(BackendType backend) => MediaPositions(backend);

    private void MediaPositions(BackendType backend)
    {
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e-media.gguf"), indexerTopK: 8, qsa: true);
        int[] prompt = Enumerable.Range(0, 40).Select(i => 3 + (i * 37) % 240).ToArray();
        int[] decode = Enumerable.Range(0, 10).Select(i => 5 + (i * 11) % 200).ToArray();
        // Rows 6..13 are the grid (T 6, H 6..7, W 6..9); the text after it continues at T 10 (the grid's extent).
        (int, int, int) Position(int i) => i < 6 ? (i, i, i) : i < 14 ? (6, 6 + (i - 6) / 4, 6 + (i - 6) % 4) : (i - 4, i - 4, i - 4);
        float[][] expected = PositionedRun(() => new Qwen4ExpRuntimeModel(path, BackendType.Cpu), prompt, decode, Position);
        float[][] actual = PositionedRun(() => new Qwen4ExpRuntimeModel(path, backend), prompt, decode, Position);
        double[] errors = RowErrors(expected, actual);
        // As SparseQsaMatches: one near-tied block pick a run is allowed, within a block's worth.
        Assert.True(errors.Count(e => e >= 1.5e-2) <= 1 && errors.All(e => e < 5e-2),
            $"{backend} media positions relL2 per row: {string.Join(", ", errors.Select(e => e.ToString("E2")))}");
    }

    private static float[][] PositionedRun(Func<ModelBase> create, int[] prompt, int[] decode, Func<int, (int T, int H, int W)>? position)
    {
        using ModelBase model = create();
        model.ResetKVCache();
        if (position != null)
        {
            var flat = new int[3 * prompt.Length];
            for (int i = 0; i < prompt.Length; i++)
                (flat[3 * i], flat[3 * i + 1], flat[3 * i + 2]) = position(i);
            ((TensorSharp.Models.Architecture.IMRoPEPositionSink)model).SetMRoPEPositions(flat);
        }
        var rows = new List<float[]> { (float[])model.ForwardRefill(prompt).Clone() };
        foreach (int token in decode)
            rows.Add((float[])model.Forward(new[] { token }).Clone());
        return rows.ToArray();
    }

    // ---- speculation: the PLE histories follow a verify's accept count; the MTP head chains the stream

    private (string Target, string Mtp) SpecFixtures(bool qsa)
        => (Fixture(qsa), Qwen4ExpSyntheticModelBuilder.WriteMtp(Path.Combine(_dir, $"q4e-mtp-{qsa}.gguf"), indexerTopK: 64));

    /// <summary>The MTP head drafting through the engine's unified step (the preset Qwen3.8 Flash Next serves with): one
    /// request and several at once give the plain greedy streams, on the managed CPU and on the CUDA executor (whose
    /// hyper-connection regions run at every width, the draft head's one-row steps included).</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public Task MtpSpeculationMatchesPlain(bool qsa) => AssertMtpSpeculation(qsa, BackendType.Cpu);

    [CudaTheory]
    [InlineData(false)]
    [InlineData(true)]
    public Task MtpSpeculationOnDirectCudaMatchesPlain(bool qsa) => AssertMtpSpeculation(qsa, BackendType.Cuda);

    /// <summary>An MTP head step that finds no device memory for its graph even after the model freed its cached graphs is
    /// given up: the speculator proposes what it drafted before it (possibly nothing) and the requests' streams stay plain
    /// greedy's, alone and three at once. It had failed the request (Qwen3.8 Flash Next on an A40, four MTP requests at once).</summary>
    [Fact]
    public async Task MtpDraftStepsWithoutDeviceMemoryLeaveThePlainStreams()
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        (string target, string mtp) = SpecFixtures(qsa: true);
        var options = new TensorSharp.Runtime.Speculative.SpeculationOptions
        {
            Enabled = true, SpeculatorName = TensorSharp.Runtime.Speculative.SpeculatorRegistry.DraftHead, MaxDraftTokens = 3, MinDraftProb = 0,
        };
        var models = new List<Qwen4ExpRuntimeModel>();
        await SpeculativeRuntimeChecks.AssertEngineSpeculationMatchesPlain(() =>
        {
            var model = new Qwen4ExpRuntimeModel(target, BackendType.Cpu, draftModelPath: mtp);
            // Every eighth draft-layer run and the retry after it find no memory: that step is lost, the next ones run.
            int runs = 0;
            model.DraftAllocationFailureForTests = () => ++runs % 8 is 5 or 6;
            models.Add(model);
            return model;
        }, options, "qwen4exp mtp draft without memory");
        Assert.True(models.Sum(m => m.DraftStepsLostToMemory) > 0, "no draft step was given up");
    }

    /// <summary>A step of several requests that finds no device memory for some of them even in pieces completes the rows
    /// that ran and takes the rest again at a later step (a decode row keeps the token it drew), and where nothing of a step
    /// of every running request ran, the later-admitted requests still in their prompts give their slots back, instead of
    /// failing the requests with the error: every request answers its whole budget, its stream the one it gives without the
    /// shortage.</summary>
    [Fact]
    public async Task StepsWithoutDeviceMemoryRunTheirRestLaterInsteadOfFailing()
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        string target = Fixture(qsa: true);
        int[][] prompts =
        {
            Enumerable.Range(0, 24).Select(i => 40 + i % 6).ToArray(),
            Enumerable.Range(0, 19).Select(i => 50 + (i * 5) % 9).ToArray(),
            Enumerable.Range(0, 27).Select(i => 44 + i % 4).ToArray(),
        };
        const int maxNew = 12;
        async Task<int[][]> Serve(int failures, Func<IReadOnlyList<string>, int[], bool> fail)
        {
            using var model = new Qwen4ExpRuntimeModel(target, BackendType.Cpu);
            int injected = 0;
            if (failures > 0)
                model.ForwardAllocationFailureForTests = (ids, counts) => injected < failures && fail(ids, counts) && ++injected > 0;
            var cfg = new TensorSharp.Runtime.Scheduling.SchedulerConfig
            {
                MaxNumBatchedTokens = 256, MaxNumRunningSequences = 4, MaxPrefillChunkSize = 16, NumBlocks = 64, BlockSize = 16,
                EnablePrefixCaching = false, StopRepetition = false,
            };
            using var engine = new TensorSharp.Runtime.Scheduling.InferenceEngine(model, cfg,
                Microsoft.Extensions.Logging.Abstractions.NullLogger.Instance);
            var gate = new TensorSharp.Runtime.Scheduling.ComputeGate();
            gate.Close();
            engine.ComputeGate = gate;
            var handles = prompts.Select((p, i) => engine.SubmitRequest(new TensorSharp.Runtime.Scheduling.SequenceState($"req{i}", p, maxNew,
                cfg.BlockSize, SamplingConfig.Greedy))).ToList();
            gate.Open();
            int[][] outputs = await Task.WhenAll(handles.Select(async h =>
            {
                var tokens = new List<int>();
                await foreach (int t in h.Tokens.ReadAllAsync()) tokens.Add(t);
                await h.Completion;
                return tokens.ToArray();
            })).WaitAsync(TimeSpan.FromMinutes(3));
            Assert.Equal(failures, injected);
            return outputs;
        }
        int[][] plain = await Serve(0, null);
        // Request 1's decode rows find no memory beside other requests, whole and in pieces, twelve times.
        int[][] decodes = await Serve(12, (ids, counts) => ids.Contains("req1") && counts.All(c => c == 1));
        // Prompt chunks that carry request 2 find none either, five times: its leading pieces run, the rest later.
        int[][] prompted = await Serve(5, (ids, counts) => ids.Contains("req2") && counts.Any(c => c > 1));
        // Every prompt step finds none, ten times: nothing of the first step runs, so the requests admitted after the first
        // give their slots back and prefill again once it finishes (the earliest stays and runs).
        int[][] yielded = await Serve(10, (ids, counts) => counts.Any(c => c > 1));
        for (int r = 0; r < prompts.Length; r++)
        {
            Assert.Equal(maxNew, plain[r].Length);
            Assert.Equal(plain[r], decodes[r]);
            Assert.Equal(plain[r], prompted[r]);
            Assert.Equal(plain[r], yielded[r]);
        }
    }

    /// <summary>The first decode step after a prompt drafts with the MTP head the trunk keeps in step, from the carry (the
    /// hyper-connection streams it chains) the prompt's plain steps left with it, and the speculating streams are plain
    /// decoding's: through the engine's unified step and through a context armed after a plain prompt.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public Task MtpFirstDecodeStepAfterThePromptDrafts(bool qsa) => MtpFirstDecodeStepDrafts(qsa, BackendType.Cpu);

    /// <summary>The same on the direct CUDA backend, where the prompt's steps must stay exactly the plain ones.</summary>
    [CudaTheory]
    [InlineData(false)]
    [InlineData(true)]
    public Task MtpFirstDecodeStepAfterThePromptDraftsOnDirectCuda(bool qsa) => MtpFirstDecodeStepDrafts(qsa, BackendType.Cuda);

    private async Task MtpFirstDecodeStepDrafts(bool qsa, BackendType backend)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        (string target, string mtp) = SpecFixtures(qsa);
        var options = new TensorSharp.Runtime.Speculative.SpeculationOptions
        {
            Enabled = true, SpeculatorName = TensorSharp.Runtime.Speculative.SpeculatorRegistry.DraftHead, MaxDraftTokens = 3, MinDraftProb = 0,
        };
        await SpeculativeRuntimeChecks.AssertFirstDecodeStepDrafts(
            () => new Qwen4ExpRuntimeModel(target, backend, draftModelPath: mtp), options, $"qwen4exp mtp qsa={qsa} {backend}");
        SpeculativeRuntimeChecks.AssertPlainPromptCarriesIntoTheFirstDraft(
            () => new Qwen4ExpRuntimeModel(target, backend, draftModelPath: mtp), $"qwen4exp mtp qsa={qsa} {backend} plain prompt");
    }

    /// <summary>
    /// QSA decode rows and verify windows on direct CUDA run as the QsaAttention region past the budget, and a window that
    /// straddles the budget runs on the ops, as its rows below the budget do when decoded alone: the MTP head drafting
    /// through the engine's unified step gives the plain greedy streams, one request and several at once, with a top-k of 8
    /// (at most 11 cells, one block a row) and of 288 over 300-token prompts (288 cells and the tail). The F16 cache, which
    /// the region takes.
    /// </summary>
    [CudaTheory]
    [InlineData(8, 0)]
    [InlineData(288, 300)]
    public async Task QsaRegionWithMtpSpeculationOnDirectCudaMatchesPlain(int indexerTopK, int promptLength)
    {
        using IDisposable dtype = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        string target = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, $"q4e-region-{indexerTopK}.gguf"), indexerTopK: indexerTopK, qsa: true);
        string mtp = Qwen4ExpSyntheticModelBuilder.WriteMtp(Path.Combine(_dir, $"q4e-region-mtp-{indexerTopK}.gguf"), indexerTopK: indexerTopK);
        var options = new TensorSharp.Runtime.Speculative.SpeculationOptions
        {
            Enabled = true, SpeculatorName = TensorSharp.Runtime.Speculative.SpeculatorRegistry.DraftHead, MaxDraftTokens = 3, MinDraftProb = 0,
        };
        int[][] prompts = promptLength == 0 ? null : new[]
        {
            Enumerable.Range(0, promptLength).Select(i => 3 + (i * 37) % 240).ToArray(),
            Enumerable.Range(0, promptLength + 7).Select(i => 40 + i % 6 + (i / 50) % 3).ToArray(),
        };
        var executors = new List<TensorSharp.Cuda.CudaGraphExecutor>();
        var models = new List<Qwen4ExpRuntimeModel>();
        await SpeculativeRuntimeChecks.AssertEngineSpeculationMatchesPlain(() =>
        {
            var model = new Qwen4ExpRuntimeModel(target, BackendType.Cuda, draftModelPath: mtp);
            executors.Add(Assert.IsType<TensorSharp.Cuda.CudaGraphExecutor>(model.GraphExecutorForTests));
            models.Add(model);
            return model;
        }, options, $"qwen4exp mtp qsa region topK={indexerTopK}", prompts: prompts);
        Assert.True(executors.All(e => e.QsaAttentionRegions > 0), "a run's QSA steps did not run as the region");
        Assert.True(models.Sum(m => m.WindowAdvances) > 0, "no verify window advanced");
    }

    /// <summary>The MTP head follows a speculating request's plain prompt (the trunk's own steps hand it their streams, the
    /// carry crossing chunks), on one device and on the last of two whole-layer stages (the draft embedding then its own
    /// input): its first draft is the one the speculator's catch-up over the same rows gives.</summary>
    [Theory]
    [InlineData(false, 1)]
    [InlineData(true, 1)]
    [InlineData(false, 2)]
    public void FollowedPromptDraftsAsItsCatchUp(bool qsa, int stages)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        (string target, string mtp) = SpecFixtures(qsa);
        SpeculativeRuntimeChecks.AssertFollowedPromptDraftsAsItsCatchUp(
            () => new Qwen4ExpRuntimeModel(target, BackendType.Cpu, draftModelPath: mtp, layerSplitDegree: stages),
            $"qwen4exp mtp qsa={qsa} stages={stages}", 1e-4);
    }

    /// <summary>A host-only table copied into process memory (on Linux, where the process can hold it beside 6 GB more:
    /// Flash Next's PLE n-gram table) holds the mapping's bytes, owned and no longer file-backed, at the address readers
    /// switch to: read from the model file (the load's path) or, given no file, copied through the mapping.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void HostOnlyTableCopiedIntoProcessMemoryKeepsItsBytes(bool readFile)
    {
        using var file = new GgufFile(Fixture(false));
        var info = file.Tensors["per_layer_token_embd.weight"];
        Assert.True(file.TryGetTensorDataPointer(info, out IntPtr pointer));
        long bytes = file.GetTensorByteCount(info);
        using var table = QuantizedWeight.CreateExternalView(pointer, bytes, (int)info.Type, (long)info.Shape[0], (long)info.Shape[1], file);
        Assert.True(table.IsFileBacked);
        var before = new byte[bytes];
        System.Runtime.InteropServices.Marshal.Copy(pointer, before, 0, (int)bytes);
        StandardDecoderModel.CopyTableToProcessMemory(table, System.Threading.CancellationToken.None, readFile ? file : null);
        Assert.False(table.IsFileBacked);
        Assert.NotEqual(pointer, table.Data);
        var after = new byte[bytes];
        System.Runtime.InteropServices.Marshal.Copy(table.Data, after, 0, (int)bytes);
        Assert.Equal(before, after);
    }

    /// <summary>The MTP head's routed experts requantized at load (the CUDA preset's TS_Q4E_MTP_EXPERTS=q2_0): the draft
    /// layer holds Q2_0 stacks, and speculation still emits the plain greedy streams (the verify decides every token).</summary>
    /// <summary>The CUDA executor's draft chain (each step's top ten read back as ids and values) drafts what the per-step
    /// head drafts - the tokens, and the speculator's confidences bit for bit - and stops after the first step below the
    /// gate, as the speculator's per-step loop stops.</summary>
    [CudaTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void DraftChainOnDirectCudaDraftsItsSteps(bool qsa)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        (string target, string mtp) = SpecFixtures(qsa);
        const int steps = 4;
        (int[] Ids, float[] Probs, int Count) Draft(bool chain, float stopBelow)
        {
            using var model = new Qwen4ExpRuntimeModel(target, BackendType.Cuda, draftModelPath: mtp);
            var spec = Assert.IsAssignableFrom<TensorSharp.Runtime.Speculative.ISpeculativeTarget>(model);
            var head = Assert.IsAssignableFrom<TensorSharp.Runtime.Speculative.IDraftHead>(model);
            Assert.True(head.SupportsDraftChain);
            int width = spec.SpecFeatureSize, vocab = model.Config.VocabSize;
            int[] prompt = Enumerable.Range(0, 17).Select(i => 40 + (i * 11) % 150).ToArray();
            int n = prompt.Length;
            var hAll = new float[n * width];
            var logits = new float[vocab];
            model.ResetKVCache();
            spec.SpecForward(prompt, hAll, logits, false);
            head.DraftCatchUp(prompt, new float[width].Concat(hAll[..((n - 1) * width)]).ToArray(), 0);
            var ids = new int[steps];
            var probs = new float[steps];
            float[] hIn = hAll[((n - 1) * width)..];
            if (chain) return (ids, probs, head.DraftChain(new[] { ArgMax(logits) }, hIn, n, steps, ids, probs, stopBelow));
            var draft = new float[vocab];
            int token = ArgMax(logits), count = 0;
            for (int i = 0; i < steps; i++)
            {
                var hOut = new float[width];
                head.DraftStep(token, hIn, n + i, draft, hOut);
                ids[i] = TensorSharp.Runtime.Speculative.DraftHeadSpeculator.ArgmaxWithTopKConfidence(draft, vocab, out probs[i]);
                count++;
                if (probs[i] < stopBelow) break;
                token = ids[i];
                hIn = hOut;
            }
            return (ids, probs, count);
        }
        var plain = Draft(chain: false, stopBelow: 0f);
        var chained = Draft(chain: true, stopBelow: 0f);
        Assert.Equal(steps, chained.Count);
        Assert.Equal(plain.Ids, chained.Ids);
        Assert.Equal(plain.Probs.Select(BitConverter.SingleToInt32Bits), chained.Probs.Select(BitConverter.SingleToInt32Bits));
        // A gate just above the second step's confidence: the chain stops after the first step below it.
        float gate = BitConverter.Int32BitsToSingle(BitConverter.SingleToInt32Bits(plain.Probs[1]) + 1);
        int expect = Array.FindIndex(plain.Probs, p => p < gate) + 1;
        var gated = Draft(chain: true, stopBelow: gate);
        Assert.Equal(expect, gated.Count);
        Assert.Equal(plain.Ids.Take(expect), gated.Ids.Take(expect));
    }

    /// <summary>The MTP head's draft chains of several requests run as one draft-layer forward a step over their slots
    /// (IBatchedSpeculativeTarget.TryDraftChainBatch, lanes padded to one row count): each lane drafts what its own chain
    /// drafts and leaves its slot as its chain does, on the managed CPU (whose executor reads the chain's top ten back as
    /// its values, through the test seam) and on the CUDA executor, where chains run in production.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void BatchedDraftChainDraftsEachLanesChain(bool qsa) => AssertBatchedDraftChain(qsa, BackendType.Cpu);

    [CudaTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void BatchedDraftChainDraftsEachLanesChainOnDirectCuda(bool qsa) => AssertBatchedDraftChain(qsa, BackendType.Cuda);

    private void AssertBatchedDraftChain(bool qsa, BackendType backend)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        (string target, string mtp) = SpecFixtures(qsa);
        SpeculativeRuntimeChecks.AssertBatchedDraftChainDraftsEachLane(
            () => new Qwen4ExpRuntimeModel(target, backend, draftModelPath: mtp) { DraftChainForTests = backend == BackendType.Cpu },
            $"qwen4exp mtp qsa={qsa} {backend}", backend == BackendType.Cpu ? 1e-5 : 1e-3);
    }

    /// <summary>Three requests speculating with the MTP head through the engine's unified step draft in one pass a step:
    /// the streams are plain decoding's and those of the requests drafting one at a time, and each request drafts and keeps
    /// what it does alone, with every draft kept (gate 0) and with the gate stopping lanes' chains at different steps.</summary>
    [Theory]
    [InlineData(false, 0f)]
    [InlineData(true, 0f)]
    [InlineData(false, 0.2f)]
    public Task BatchedDraftChainsSpeculateAsEachRequest(bool qsa, float gate) => AssertBatchedDraftChains(qsa, gate, BackendType.Cpu);

    [CudaTheory]
    [InlineData(false, 0f)]
    [InlineData(true, 0f)]
    [InlineData(false, 0.2f)]
    public Task BatchedDraftChainsSpeculateAsEachRequestOnDirectCuda(bool qsa, float gate) => AssertBatchedDraftChains(qsa, gate, BackendType.Cuda);

    private async Task AssertBatchedDraftChains(bool qsa, float gate, BackendType backend)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        (string target, string mtp) = SpecFixtures(qsa);
        var options = new TensorSharp.Runtime.Speculative.SpeculationOptions
        {
            Enabled = true, SpeculatorName = TensorSharp.Runtime.Speculative.SpeculatorRegistry.DraftHead, MaxDraftTokens = 3, MinDraftProb = gate,
        };
        await SpeculativeRuntimeChecks.AssertBatchedDraftChainsDraftAsEachRequest(
            () => new Qwen4ExpRuntimeModel(target, backend, draftModelPath: mtp) { DraftChainForTests = backend == BackendType.Cpu },
            options, $"qwen4exp mtp qsa={qsa} gate={gate} {backend}");
    }

    [Theory]
    [InlineData(BackendType.Cpu)]
    public Task Q2_0DraftExpertsSpeculateAsPlain(BackendType backend) => AssertQ2_0DraftExperts(backend);

    [CudaTheory]
    [InlineData(BackendType.Cuda)]
    public Task Q2_0DraftExpertsSpeculateAsPlainOnDirectCuda(BackendType backend) => AssertQ2_0DraftExperts(backend);

    private async Task AssertQ2_0DraftExperts(BackendType backend)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        (string target, string mtp) = SpecFixtures(qsa: false);
        Qwen4ExpRuntimeModel.DraftExpertTypeForTests.Value = TensorSharp.Models.WeightRequant.GgmlTypeQ2_0;
        try
        {
            using (var probe = new Qwen4ExpRuntimeModel(target, backend, draftModelPath: mtp))
                Assert.Equal(TensorSharp.Models.WeightRequant.GgmlTypeQ2_0, probe.DraftExpertType);
            var options = new TensorSharp.Runtime.Speculative.SpeculationOptions
            {
                Enabled = true, SpeculatorName = TensorSharp.Runtime.Speculative.SpeculatorRegistry.DraftHead, MaxDraftTokens = 3, MinDraftProb = 0,
            };
            await SpeculativeRuntimeChecks.AssertEngineSpeculationMatchesPlain(
                () => new Qwen4ExpRuntimeModel(target, backend, draftModelPath: mtp), options, $"qwen4exp q2_0 mtp experts {backend}");
        }
        finally
        {
            Qwen4ExpRuntimeModel.DraftExpertTypeForTests.Value = null;
        }
    }

    /// <summary>A draft head scoring a vocabulary prefix (the family's base vocabulary) proposes from the full head's
    /// logits over those ids, bit for bit (CUDA computes the prefix's rows alone), the rest never drafted.</summary>
    [Theory]
    [InlineData(BackendType.Cpu)]
    public void DraftVocabularyPrefixScoresTheFullHeadsLogits(BackendType backend) => AssertDraftVocabularyPrefix(backend);

    [CudaTheory]
    [InlineData(BackendType.Cuda)]
    public void DraftVocabularyPrefixScoresTheFullHeadsLogitsOnDirectCuda(BackendType backend) => AssertDraftVocabularyPrefix(backend);

    private void AssertDraftVocabularyPrefix(BackendType backend)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        (string target, string mtp) = SpecFixtures(qsa: false);
        float[] Draft(int? vocabulary)
        {
            using var model = new Qwen4ExpRuntimeModel(target, backend, draftModelPath: mtp) { DraftVocabularyForTests = vocabulary };
            var spec = (TensorSharp.Runtime.Speculative.ISpeculativeModel)model;
            int feat = spec.SpecFeatureSize, vocab = model.Config.VocabSize;
            int[] prompt = Enumerable.Range(0, 13).Select(i => 30 + (i * 7) % 90).ToArray();
            var rows = new float[prompt.Length * feat];
            var logits = new float[vocab];
            spec.SpecForward(prompt, rows, logits, false);
            spec.DraftCatchUp(prompt[1..], rows[..((prompt.Length - 1) * feat)], 1);
            var draft = new float[vocab];
            spec.DraftStep(ArgMax(logits), rows[((prompt.Length - 1) * feat)..], prompt.Length, draft, new float[feat]);
            return draft;
        }
        float[] full = Draft(null);
        int half = full.Length / 2;
        float[] prefix = Draft(half);
        int differ = 0;
        for (int i = 0; i < half; i++)
            if (BitConverter.SingleToInt32Bits(prefix[i]) != BitConverter.SingleToInt32Bits(full[i])) differ++;
        Assert.True(differ == 0, $"{backend}: {differ} of the prefix head's {half} logits differ from the full head's");
        for (int i = half; i < prefix.Length; i++)
            Assert.True(float.IsNegativeInfinity(prefix[i]), $"{backend}: id {i} past the draft vocabulary scored {prefix[i]}");
    }

    [CudaTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void FollowedPromptDraftsAsItsCatchUpOnDirectCuda(bool qsa)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        (string target, string mtp) = SpecFixtures(qsa);
        SpeculativeRuntimeChecks.AssertFollowedPromptDraftsAsItsCatchUp(
            () => new Qwen4ExpRuntimeModel(target, BackendType.Cuda, draftModelPath: mtp), $"qwen4exp mtp qsa={qsa} cuda", 2e-3);
    }

    private async Task AssertMtpSpeculation(bool qsa, BackendType backend)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        (string target, string mtp) = SpecFixtures(qsa);
        var options = new TensorSharp.Runtime.Speculative.SpeculationOptions
        {
            Enabled = true, SpeculatorName = TensorSharp.Runtime.Speculative.SpeculatorRegistry.DraftHead, MaxDraftTokens = 3, MinDraftProb = 0,
        };
        var models = new List<Qwen4ExpRuntimeModel>();
        await SpeculativeRuntimeChecks.AssertEngineSpeculationMatchesPlain(() =>
        {
            var model = new Qwen4ExpRuntimeModel(target, backend, draftModelPath: mtp);
            models.Add(model);
            return model;
        }, options, $"qwen4exp mtp qsa={qsa} {backend}");
        // The verify windows ran as the kept window of their width advanced to their positions (recorded on CUDA).
        int windows = models.Sum(m => m.WindowAdvances);
        Assert.True(windows > 0, $"{backend} qsa={qsa}: no verify window advanced");
        // So did the draft layer's steps (each draft one position on from the last).
        int drafts = models.Sum(m => m.DraftAdvances);
        Assert.True(drafts > 0, $"{backend} qsa={qsa}: no draft step advanced");
    }

    /// <summary>The same prompt sent again resumes at its very end from the checkpoint taken after its (unsplit) last
    /// step, which kept that step's last logits: nothing is prefilled, the state (recurrences, PLE histories, QSA keys)
    /// is the clone at the prompt's end, and the stream is the one the run that computed the row gave - decoding plainly
    /// and with the MTP head drafting from the resumed state.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task AnIdenticalPromptResumesAtItsEndOnTheManagedCpu(bool speculate)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        (string target, string mtp) = SpecFixtures(qsa: true);
        using var model = new Qwen4ExpRuntimeModel(target, BackendType.Cpu, draftModelPath: speculate ? mtp : null);
        var cfg = new TensorSharp.Runtime.Scheduling.SchedulerConfig
        {
            MaxNumBatchedTokens = 256,
            MaxNumRunningSequences = 4,
            NumBlocks = 64,
            BlockSize = 16,
            EnablePrefixCaching = true,
            StopRepetition = false,
            Speculation = new TensorSharp.Runtime.Speculative.SpeculationOptions
            {
                Enabled = speculate, SpeculatorName = TensorSharp.Runtime.Speculative.SpeculatorRegistry.DraftHead,
                MaxDraftTokens = 3, MinDraftProb = 0,
            },
        };
        using var engine = new TensorSharp.Runtime.Scheduling.InferenceEngine(model, cfg,
            Microsoft.Extensions.Logging.Abstractions.NullLogger.Instance);
        int[] prompt = Enumerable.Range(0, 40).Select(i => 40 + (i * 7) % 150).ToArray();
        async Task<(int[] Tokens, int Reused)> Serve(string id)
        {
            var handle = engine.SubmitRequest(new TensorSharp.Runtime.Scheduling.SequenceState(id, prompt, 12, cfg.BlockSize,
                SamplingConfig.Greedy, cacheScope: "conversation"));
            var tokens = new List<int>();
            await foreach (int t in handle.Tokens.ReadAllAsync())
                tokens.Add(t);
            var completion = await handle.Completion;
            await engine.WhenStepSettledAsync();
            return (tokens.ToArray(), completion.PrefixCacheReusedTokens);
        }
        var first = await Serve("first").WaitAsync(TimeSpan.FromMinutes(3));
        int verified = model.BatchedSpecVerifySteps;
        var again = await Serve("again").WaitAsync(TimeSpan.FromMinutes(3));
        Assert.Equal(0, first.Reused);
        Assert.Equal(prompt.Length, again.Reused);
        Assert.True(first.Tokens.Length > 0, "the first run produced nothing");
        Assert.Equal(first.Tokens, again.Tokens);
        if (speculate)
            Assert.True(model.BatchedSpecVerifySteps > verified, "the resumed request never verified a draft");
    }

    /// <summary>n-gram drafts (accepted and rejected): the verify keeps each row's recurrent and PLE state, and the
    /// accept count commits the kept prefix's n-gram and conv histories.</summary>
    /// <summary>Tensor parallelism as per-rank graphs on two simulated devices: the heads and experts split, the
    /// hyper-connections, PLE and QSA indexer whole on each rank; the same logits as one device, with QSA dense and
    /// selecting (a top-k of 8 over a 40-token prompt: every rank must pick the same blocks).</summary>
    /// <summary>Whole-layer stages (--layer-split 2) on the managed CPU: the PLE layer, the QSA layers and the hyper-connection
    /// streams pass stage to stage as the residual rows, and every row answers as one device's (Qwen4ExpModel's layer
    /// placement was held to this by Qwen4ExpLayerSplitTests).</summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void StagesMatchOneDeviceOnTheManagedCpu(bool qsa, bool chunkedPrompt)
    {
        string path = Fixture(qsa);
        ModelBase Staged()
        {
            var model = new Qwen4ExpRuntimeModel(path, BackendType.Cpu, layerSplitDegree: 2);
            Assert.Equal(2, model.Mesh.Stages);
            return model;
        }
        AssertClose(Run(() => new Qwen4ExpRuntimeModel(path, BackendType.Cpu), chunkedPrompt), Run(Staged, chunkedPrompt), 1e-5,
            $"stages2 qsa={qsa} chunked={chunkedPrompt}");
    }

    /// <summary>Whole-layer stages on two GPUs (--backend cuda --layer-split 2) on the CUDA executor: every row answers as
    /// one GPU's (the runtime's placement in place of the direct engine's, Qwen4ExpCudaEngineTests.ALayerSplit_AnswersAsOneDevice).</summary>
    [MultiCudaTheory(2)]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void StagesOnTwoGpusMatchOneGpu(bool qsa, bool chunkedPrompt)
    {
        using IDisposable f32 = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        string path = Fixture(qsa);
        ModelBase Staged()
        {
            var model = new Qwen4ExpRuntimeModel(path, BackendType.Cuda, layerSplitDegree: 2);
            Assert.Equal(2, model.Mesh.Stages);
            return model;
        }
        AssertClose(Run(() => new Qwen4ExpRuntimeModel(path, BackendType.Cuda), chunkedPrompt), Run(Staged, chunkedPrompt), 1e-4,
            $"cuda stages2 qsa={qsa} chunked={chunkedPrompt}");
    }

    /// <summary>Per-rank graphs on two GPUs (--backend cuda --tp 2, the P2P all-reduce): every row answers as one GPU's.</summary>
    [MultiCudaTheory(2)]
    [InlineData(false)]
    [InlineData(true)]
    public void RankGraphsOnTwoGpusMatchOneGpu(bool qsa)
    {
        using IDisposable f32 = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, $"q4e-cuda-tp-{qsa}.gguf"), indexerTopK: 64, qsa: qsa,
            projectionType: SyntheticGguf.GgmlType.BF16, expertGateUpType: SyntheticGguf.GgmlType.BF16, expertDownType: SyntheticGguf.GgmlType.BF16);
        using var group = new TensorSharp.Cuda.TensorParallelGroup(2);
        ModelBase Placed()
        {
            var model = new Qwen4ExpRuntimeModel(path, BackendType.Cuda, tpDegree: 2, tpGroup: group);
            Assert.Equal(2, model.Mesh.TensorParallel);
            return model;
        }
        // The ranks' BF16 products run on BF16-rounded activations (tensor cores), as Qwen35RuntimeTests'
        // DirectCudaRankGraphsMatchOneDevice allows: 1.0-3.0e-3 measured on two RTX 2000 Ada.
        AssertClose(Run(() => new Qwen4ExpRuntimeModel(path, BackendType.Cuda), false), Run(Placed, false), 5e-3, $"cuda tp2 qsa={qsa}");
    }

    /// <summary>Routed experts on the host (--cpu-moe) across two GPU stages: every row answers as one GPU's with its experts
    /// resident, within the host kernels' rounding (activations to Q8_K, as ggml's CPU backend; this fixture's prompt is
    /// short enough for the host to compute it).</summary>
    [MultiCudaFact(2)]
    public void HostExpertsOnTwoGpuStagesMatchOneGpu()
    {
        using IDisposable f32 = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        string path = Fixture(qsa: true);
        float[][] reference = Run(() => new Qwen4ExpRuntimeModel(path, BackendType.Cuda), false);
        float[][] offloaded;
        using (MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests())
            offloaded = Run(() =>
            {
                var model = new Qwen4ExpRuntimeModel(path, BackendType.Cuda, layerSplitDegree: 2);
                Assert.Equal(2, model.Mesh.Stages);
                return model;
            }, false);
        double[] errors = RowErrors(reference, offloaded);
        // As Qwen35RuntimeTests' host-expert bound (2.5e-2); 4.7-6.6e-3 measured on two RTX 2000 Ada.
        Assert.True(errors.All(e => e < 2.5e-2), $"cuda stages2 --cpu-moe relL2 per row: {string.Join(", ", errors.Select(e => e.ToString("E2")))}");
    }

    /// <summary>A decode step one position on runs again without a trace, its PLE rows and QSA pooled blocks refilled:
    /// every logit is the traced step's, while QSA attends densely and once it selects past its budget (~67 cells on
    /// this fixture: those steps trace again), on one device and over two layer-split stages (each keeps its own step).</summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void AdvancedDecodeStepsMatchTracedOnes(bool stages, bool managedCpu)
    {
        using IDisposable f32 = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        string path = Fixture(qsa: true);
        BackendType backend = managedCpu ? BackendType.Cpu : TestGates.PinnedGgmlBackend;
        List<float[]> Run(bool advance, out int advances)
        {
            using var model = stages ? new Qwen4ExpRuntimeModel(path, backend, layerSplitDegree: 2) : new Qwen4ExpRuntimeModel(path, backend);
            Assert.Equal(stages ? 2 : 1, model.Mesh.Stages);
            model.DecodeAdvanceDisabled = !advance;
            var unified = (TensorSharp.Runtime.Scheduling.IUnifiedBatchModel)model;
            unified.EnsureSequenceSlot("a", 320);
            int[] prompt = Enumerable.Range(0, 20).Select(i => 3 + (i * 37) % 240).ToArray();
            var logits = new float[1][];
            Assert.True(unified.TryForwardUnified(new[] { "a" }, new[] { prompt }, new[] { 0 }, logits));
            var trace = new List<float[]>();
            int length = prompt.Length, next = ArgMax(logits[0]);
            for (int t = 0; t < 90; t++)
            {
                Assert.True(unified.TryForwardUnified(new[] { "a" }, new[] { new[] { next } }, new[] { length }, logits));
                trace.Add((float[])logits[0].Clone());
                next = ArgMax(logits[0]);
                length++;
            }
            advances = model.DecodeAdvances;
            return trace;
        }

        List<float[]> traced = Run(advance: false, out int none);
        List<float[]> advanced = Run(advance: true, out int advances);
        Assert.Equal(0, none);
        // The dense steps after the first two advance (each stage's), the selecting ones trace.
        Assert.True(advances >= (stages ? 80 : 40), $"{advances} decode steps advanced");
        Assert.True(advances < (stages ? 180 : 90), $"{advances} decode steps advanced: the selecting ones should trace");
        for (int i = 0; i < traced.Count; i++)
            Assert.True(traced[i].AsSpan().SequenceEqual(advanced[i]), $"step {i}: advanced logits differ");
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void RankGraphsMatchOneDeviceOnTheManagedCpu(bool qsa, bool chunkedPrompt)
    {
        // BF16 projections and experts: Q8_0 ones quantize the activations, and the ranks' repacked in-projections
        // round apart from one device's by that noise (8.5e-3 for Qwen 3.5's dense fixture, 1.7e-5 in BF16).
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, $"q4e-tp-{qsa}.gguf"), indexerTopK: 64, qsa: qsa,
            projectionType: SyntheticGguf.GgmlType.BF16, expertGateUpType: SyntheticGguf.GgmlType.BF16, expertDownType: SyntheticGguf.GgmlType.BF16);
        var group = new SimulatedDeviceGroup(2);
        ModelBase Placed()
        {
            var model = new Qwen4ExpRuntimeModel(path, BackendType.Cpu, tpDegree: 2, tpGroup: group);
            Assert.Equal(2, model.Mesh.TensorParallel);
            return model;
        }
        AssertClose(Run(() => new Qwen4ExpRuntimeModel(path, BackendType.Cpu), chunkedPrompt), Run(Placed, chunkedPrompt), 1e-4,
            $"tp2 qsa={qsa} chunked={chunkedPrompt}");
        Assert.True(group.AllReduceCount > 0, "the ranks never reduced");
    }

    /// <summary>A family whose projections' inputs split on their quantization blocks over the ranks keeps the default layout:
    /// no layer gathers, the down projections and the attention output split by their input columns, and the ranks' partial
    /// sums answer as before (the gathered layout is taken only where an input does not split, or where a family keeps one
    /// device's rows).</summary>
    [Fact]
    public void RanksWhoseInputsSplitKeepTheDefaultLayout()
    {
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e-tp-default.gguf"), indexerTopK: 64, qsa: false,
            projectionType: SyntheticGguf.GgmlType.BF16, expertGateUpType: SyntheticGguf.GgmlType.BF16, expertDownType: SyntheticGguf.GgmlType.BF16);
        using var model = new Qwen4ExpRuntimeModel(path, BackendType.Cpu, tpDegree: 2, tpGroup: new SimulatedDeviceGroup(2));
        Assert.True(model.RunsRankGraphs);
        Assert.Equal((0, 0), model.GatheredLayersForTests);
        var downs = model.WeightShardPlan.Specs.Where(x => x.Role is WeightRole.ExpertDown or WeightRole.SharedExpertDown or WeightRole.AttentionOutput).ToArray();
        Assert.NotEmpty(downs);
        Assert.All(downs, x => Assert.Equal(WeightShardAxis.InputColumns, x.Axis));
    }

    /// <summary>The gathered expert and attention-output layout (StandardDecoderModel.GatheredExperts.cs: the runtime takes it
    /// where a down projection's input does not split on its quantization blocks; forced here by the test seam) on another MoE
    /// family: its experts and attention output rows over gathered inputs, its recurrent mixers' outputs still summed, within
    /// the same bound as the default layout.</summary>
    [Fact]
    public void GatheredRankGraphsMatchOneDeviceOnTheManagedCpu()
    {
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e-tp-gathered.gguf"), indexerTopK: 64, qsa: true,
            projectionType: SyntheticGguf.GgmlType.BF16, expertGateUpType: SyntheticGguf.GgmlType.BF16, expertDownType: SyntheticGguf.GgmlType.BF16);
        var group = new SimulatedDeviceGroup(2);
        StandardDecoderModel.GatheredExpertsForTests.Value = true;
        try
        {
            AssertClose(Run(() => new Qwen4ExpRuntimeModel(path, BackendType.Cpu), chunkedPrompt: true),
                Run(() => new Qwen4ExpRuntimeModel(path, BackendType.Cpu, tpDegree: 2, tpGroup: group), chunkedPrompt: true), 1e-4, "tp2 gathered");
        }
        finally
        {
            StandardDecoderModel.GatheredExpertsForTests.Value = false;
        }
        Assert.True(group.AllReduceCount > 0, "the ranks never reduced");
    }

    /// <summary>The hybrid (--tp 2 --layer-split 2) on four simulated devices: every whole-layer stage runs its layers as
    /// per-rank graphs over its own pair, the stream (with the per-layer embeddings and hyper-connection streams) passing from
    /// stage to stage, and every row answers as one device's.</summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, true)]
    public void HybridRankGraphsMatchOneDeviceOnTheManagedCpu(bool qsa, bool chunkedPrompt)
    {
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, $"q4e-hybrid-{qsa}.gguf"), indexerTopK: 64, qsa: qsa,
            projectionType: SyntheticGguf.GgmlType.BF16, expertGateUpType: SyntheticGguf.GgmlType.BF16, expertDownType: SyntheticGguf.GgmlType.BF16);
        ModelBase Placed()
        {
            var model = new Qwen4ExpRuntimeModel(path, BackendType.Cpu, layerSplitDegree: 2, tpDegree: 2, tpGroup: new SimulatedDeviceGroup(4));
            Assert.Equal(2, model.Mesh.TensorParallel);
            Assert.Equal(2, model.Mesh.Stages);
            Assert.True(model.RunsRankGraphs, "the hybrid's stages do not run per-rank graphs");
            return model;
        }
        AssertClose(Run(() => new Qwen4ExpRuntimeModel(path, BackendType.Cpu), chunkedPrompt), Run(Placed, chunkedPrompt), 1e-4,
            $"tp2 x stages2 qsa={qsa} chunked={chunkedPrompt}");
    }

    /// <summary>The hybrid's whole-layer stages are planned as --layer-split's: a weight no device holds (the per-layer embedding
    /// table, read from the mapping; here it outweighs the layers, as Flash Next's) weighs nothing. The hybrid had counted it as
    /// the last stage's head bytes, leaving that stage the fewest layers it could (DeepSeek V4.1 1017's 126 GB host-gathered
    /// Engram table: 72 GB a GPU on stage 0, 6.7 GB on stage 1).</summary>
    [Fact]
    public void HybridStagesArePlannedAsTheLayerSplits()
    {
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e-hybrid-plan.gguf"), qsa: false, pleVocabScale: 512);
        int[] Stages(StandardDecoderModel model)
        {
            using (model) return Enumerable.Range(0, model.Config.NumLayers).Select(model.Mesh.StageOf).ToArray();
        }
        int[] split = Stages(new Qwen4ExpRuntimeModel(path, BackendType.Cpu, layerSplitDegree: 2));
        int[] hybrid = Stages(new Qwen4ExpRuntimeModel(path, BackendType.Cpu, layerSplitDegree: 2, tpDegree: 2, tpGroup: new SimulatedDeviceGroup(4)));
        string stages = $"--layer-split 2: [{string.Join(",", split)}]; the hybrid's: [{string.Join(",", hybrid)}]";
        Assert.True(split.Contains(0) && split.Contains(1), stages);
        Assert.True(split.SequenceEqual(hybrid), stages);
    }

    [Fact]
    public void RankGraphsSelectTheSameQsaBlocksAsOneDevice()
    {
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e-sparse-tp.gguf"), indexerTopK: 8, qsa: true,
            projectionType: SyntheticGguf.GgmlType.BF16, expertGateUpType: SyntheticGguf.GgmlType.BF16, expertDownType: SyntheticGguf.GgmlType.BF16);
        int[] prompt = Enumerable.Range(0, 40).Select(i => 3 + (i * 37) % 240).ToArray();
        int[] decode = Enumerable.Range(0, 12).Select(i => 5 + (i * 11) % 200).ToArray();
        float[][] Rows(ModelBase model)
        {
            using (model)
            {
                var rows = new List<float[]> { (float[])model.ForwardRefill(prompt).Clone() };
                foreach (int token in decode) rows.Add((float[])model.Forward(new[] { token }).Clone());
                return rows.ToArray();
            }
        }
        double[] errors = RowErrors(Rows(new Qwen4ExpRuntimeModel(path, BackendType.Cpu)),
            Rows(new Qwen4ExpRuntimeModel(path, BackendType.Cpu, tpDegree: 2, tpGroup: new SimulatedDeviceGroup(2))));
        // Partial sums only reorder the additions: one near-tied block pick a run is allowed, within a block's worth.
        Assert.True(errors.Count(e => e >= 1e-4) <= 1 && errors.All(e => e < 5e-2),
            $"tp2 sparse qsa relL2 per row: {string.Join(", ", errors.Select(e => e.ToString("E2")))}");
    }

    [Fact]
    public void SpeculationMatchesPlainGreedyOnTheManagedCpu()
    {
        var (target, mtp) = SpecFixtures(qsa: false);
        SpeculativeRuntimeChecks.AssertMatchesPlainGreedy(() => new Qwen4ExpRuntimeModel(target, BackendType.Cpu), "qwen4exp cpu");
        SpeculativeRuntimeChecks.AssertDraftHeadMatchesPlainGreedy(() => new Qwen4ExpRuntimeModel(target, BackendType.Cpu, mtp), "qwen4exp cpu mtp");
    }

    /// <summary>The MTP head under tensor parallelism and the hybrid: the trunk runs as per-rank graphs, the (unsharded) draft
    /// layer as one device's graph on the last stage's rank 0, reading the hyper-connection streams it chains. It ran per op
    /// there, which has no form of this family's draft input, and every drafting request failed (rmsnorm over the streams).</summary>
    [Theory]
    [InlineData(2, 1)]
    [InlineData(2, 2)]
    public void MtpUnderTensorParallelismMatchesPlainGreedy(int tp, int stages)
    {
        // BF16 projections and experts: the ranks' partial sums keep near-tied logits apart by less than Q8_0's activations.
        string target = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e-mtp-tp.gguf"), indexerTopK: 64, qsa: false,
            projectionType: SyntheticGguf.GgmlType.BF16, expertGateUpType: SyntheticGguf.GgmlType.BF16, expertDownType: SyntheticGguf.GgmlType.BF16);
        string mtp = Qwen4ExpSyntheticModelBuilder.WriteMtp(Path.Combine(_dir, "q4e-mtp-tp-head.gguf"), indexerTopK: 64);
        SpeculativeRuntimeChecks.AssertDraftHeadMatchesPlainGreedy(
            () => new Qwen4ExpRuntimeModel(target, BackendType.Cpu, mtp, layerSplitDegree: stages, tpDegree: tp, tpGroup: new SimulatedDeviceGroup(tp * stages)),
            $"qwen4exp mtp tp={tp} stages={stages}", tieTolerance: 1e-3);
    }

    [MlxFact]
    public void SpeculationMatchesPlainGreedyOnMlx()
    {
        var (target, mtp) = SpecFixtures(qsa: false);
        SpeculativeRuntimeChecks.AssertMatchesPlainGreedy(() => new Qwen4ExpRuntimeModel(target, BackendType.Mlx), "qwen4exp mlx");
        SpeculativeRuntimeChecks.AssertDraftHeadMatchesPlainGreedy(() => new Qwen4ExpRuntimeModel(target, BackendType.Mlx, mtp), "qwen4exp mlx mtp");
    }

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData(1e-2)]
    public void SpeculationMatchesPlainGreedyOnGgmlCpu(double tieTolerance) => SpeculationOnGgml(BackendType.GgmlCpu, tieTolerance);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(0)]
    public void SpeculationMatchesPlainGreedyOnGgmlMetal(double tieTolerance) => SpeculationOnGgml(BackendType.GgmlMetal, tieTolerance);

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(1e-2)]
    public void SpeculationMatchesPlainGreedyOnGgmlCuda(double tieTolerance) => SpeculationOnGgml(BackendType.GgmlCuda, tieTolerance);

    /// <summary>ggml_cpu and ggml_cuda round a verify window's activations unlike one row's: the streams may part
    /// only at near-ties, to the runner-up.</summary>
    private void SpeculationOnGgml(BackendType backend, double tieTolerance)
    {
        var (target, mtp) = SpecFixtures(qsa: true);
        SpeculativeRuntimeChecks.AssertMatchesPlainGreedy(() => new Qwen4ExpRuntimeModel(target, backend), $"qwen4exp {backend}", tieTolerance: tieTolerance);
        SpeculativeRuntimeChecks.AssertDraftHeadMatchesPlainGreedy(() => new Qwen4ExpRuntimeModel(target, backend, mtp), $"qwen4exp {backend} mtp",
            tieTolerance: tieTolerance);
    }

    /// <summary>The runtime's draft layer computes what Qwen4ExpModel's MTP head does (which runs on GGML only):
    /// prompt catch-up and two chained draft steps.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(BackendType.GgmlMetal)]
    public void MtpDraftsMatchQwen4ExpModelOnMetal(BackendType backend) => MtpDraftsMatch(backend);

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData(BackendType.GgmlCpu)]
    public void MtpDraftsMatchQwen4ExpModelOnGgmlCpu(BackendType backend) => MtpDraftsMatch(backend);

    private void MtpDraftsMatch(BackendType backend)
    {
        var (target, mtp) = SpecFixtures(qsa: true);
        float[][] legacy = LegacyGolden("mtp_drafts_ggmlcpu");
        List<float[]> actual;
        using (var runtime = new Qwen4ExpRuntimeModel(target, backend, mtp))
            actual = DraftTrace(runtime);
        double[] rel = Errors(legacy, actual.ToArray());
        Assert.True(rel.All(r => r <= 3e-2), $"{backend}: draft rows relL2 from Qwen4ExpModel: {string.Join(", ", rel.Select(r => r.ToString("E2")))}");
    }

    // ---- DFlash: the drafter reads the hc-stream mean of the residual entering its target layers

    private (string Target, string Draft) DFlashFixtures(bool qsa)
        => (Fixture(qsa), Qwen4ExpSyntheticModelBuilder.WriteDFlash(Path.Combine(_dir, "q4e-dflash.gguf")));

    /// <summary>The feature rows a prompt and a verify capture, and their logits, match Qwen4ExpModel's native taps
    /// (which run on GGML only).</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(BackendType.GgmlMetal)]
    public void DFlashFeaturesMatchQwen4ExpModelOnMetal(BackendType backend) => DFlashFeaturesMatch(backend);

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData(BackendType.GgmlCpu)]
    public void DFlashFeaturesMatchQwen4ExpModelOnGgmlCpu(BackendType backend) => DFlashFeaturesMatch(backend);

    private void DFlashFeaturesMatch(BackendType backend)
    {
        var (target, draft) = DFlashFixtures(qsa: true);
        float[][] legacy = LegacyGolden("dflash_features_ggmlcpu"), actual;
        using (var runtime = new Qwen4ExpRuntimeModel(target, backend, draft))
            actual = FeatureTrace(runtime);
        double[] rel = Errors(legacy, actual);
        Assert.True(rel.All(r => r <= 2e-2), $"{backend}: DFlash rows relL2 from Qwen4ExpModel: {string.Join(", ", rel.Select(r => r.ToString("E2")))}");
    }

    /// <summary>Each prompt row's features, then a 3-row verify's features and logits.</summary>
    private static float[][] FeatureTrace(ModelBase model)
    {
        var spec = Assert.IsAssignableFrom<TensorSharp.Runtime.Speculative.ISpeculativeTarget>(model);
        var head = Assert.IsAssignableFrom<TensorSharp.Runtime.Speculative.IDraftHead>(model);
        Assert.Equal(TensorSharp.Runtime.Speculative.DraftHeadKind.Block, head.DraftHeadKind);
        int width = spec.SpecFeatureSize, vocab = model.Config.VocabSize;
        Assert.Equal(3 * Qwen4ExpSyntheticModelBuilder.Hidden, width);
        int[] prompt = Enumerable.Range(0, 17).Select(i => 40 + (i * 11) % 150).ToArray();
        int[] window = { 41, 9, 130 };
        var rows = new List<float[]>();
        model.ResetKVCache();
        var hAll = new float[prompt.Length * width];
        var logits = new float[vocab];
        spec.SpecForward(prompt, hAll, logits, false);
        for (int r = 0; r < prompt.Length; r++) rows.Add(hAll[(r * width)..((r + 1) * width)]);
        rows.Add((float[])logits.Clone());
        var hWindow = new float[window.Length * width];
        var windowLogits = new float[window.Length * vocab];
        spec.SpecForward(window, hWindow, windowLogits, true);
        for (int r = 0; r < window.Length; r++)
        {
            rows.Add(hWindow[(r * width)..((r + 1) * width)]);
            rows.Add(windowLogits[(r * vocab)..((r + 1) * vocab)]);
        }
        // Every tapped layer of every row was written (zeros would compare equal to zeros).
        foreach (float[] features in hAll.Chunk(width).Concat(hWindow.Chunk(width)))
            for (int tap = 0; tap < 3; tap++)
                Assert.Contains(features.Skip(tap * Qwen4ExpSyntheticModelBuilder.Hidden).Take(Qwen4ExpSyntheticModelBuilder.Hidden), v => v != 0);
        return rows.ToArray();
    }

    [Fact]
    public void DFlashSpeculationMatchesPlainGreedyOnTheManagedCpu()
    {
        var (target, draft) = DFlashFixtures(qsa: false);
        SpeculativeRuntimeChecks.AssertBlockDraftMatchesPlainGreedy(() => new Qwen4ExpRuntimeModel(target, BackendType.Cpu, draft), "qwen4exp cpu dflash");
    }

    /// <summary>The engine's unified step drafts each request's blocks over its own DFlash ring (the prompt's
    /// feature rows captured by the batched prefill) and verifies every window in one forward: one request or several
    /// at once give the plain greedy streams; so do n-gram drafts.</summary>
    [Theory]
    [InlineData(SpeculatorRegistry.Block)]
    [InlineData(SpeculatorRegistry.NGram)]
    public async Task EngineSpeculationMatchesPlainOnTheManagedCpu(string speculator)
    {
        var (target, draft) = DFlashFixtures(qsa: false);
        var options = new SpeculationOptions { Enabled = true, SpeculatorName = speculator, MaxDraftTokens = 3, MinDraftProb = 0 };
        await SpeculativeRuntimeChecks.AssertEngineSpeculationMatchesPlain(() => new Qwen4ExpRuntimeModel(target, BackendType.Cpu, draft),
            options, $"qwen4exp cpu {speculator}");
    }

    /// <summary>A reply that opens a tool call brings that call's grammar in, wherever in a verify window its marker stands:
    /// block and n-gram drafts give the streams of the same requests decoding plainly, also where the model picks the greedy
    /// ids itself, as on a GPU.</summary>
    [Theory]
    [InlineData(SpeculatorRegistry.Block, false)]
    [InlineData(SpeculatorRegistry.NGram, false)]
    [InlineData(SpeculatorRegistry.Block, true)]
    [InlineData(SpeculatorRegistry.NGram, true)]
    public async Task AGrammarTheReplyBringsInIsFollowedBesideDrafts(string speculator, bool deviceIds)
    {
        var (target, draft) = DFlashFixtures(qsa: false);
        var options = new SpeculationOptions { Enabled = true, SpeculatorName = speculator, MaxDraftTokens = 3, MinDraftProb = 0 };
        await SpeculativeRuntimeChecks.AssertGrammarTheReplyBringsInIsFollowed(
            () => new Qwen4ExpRuntimeModel(target, BackendType.Cpu, draft) { GreedyIdHeadsForTests = deviceIds },
            options, $"qwen4exp cpu {speculator}{(deviceIds ? ", device ids" : "")}");
    }

    [MlxFact]
    public void DFlashSpeculationMatchesPlainGreedyOnMlx()
    {
        var (target, draft) = DFlashFixtures(qsa: false);
        SpeculativeRuntimeChecks.AssertBlockDraftMatchesPlainGreedy(() => new Qwen4ExpRuntimeModel(target, BackendType.Mlx, draft), "qwen4exp mlx dflash");
    }

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData(BackendType.GgmlCpu, 1e-2)]
    public void DFlashSpeculationMatchesPlainGreedyOnGgmlCpu(BackendType backend, double tieTolerance) => DFlashSpeculationOnGgml(backend, tieTolerance);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(BackendType.GgmlMetal, 0)]
    public void DFlashSpeculationMatchesPlainGreedyOnGgmlMetal(BackendType backend, double tieTolerance) => DFlashSpeculationOnGgml(backend, tieTolerance);

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(BackendType.GgmlCuda, 1e-2)]
    public void DFlashSpeculationMatchesPlainGreedyOnGgmlCuda(BackendType backend, double tieTolerance) => DFlashSpeculationOnGgml(backend, tieTolerance);

    private void DFlashSpeculationOnGgml(BackendType backend, double tieTolerance)
    {
        var (target, draft) = DFlashFixtures(qsa: true);
        SpeculativeRuntimeChecks.AssertBlockDraftMatchesPlainGreedy(() => new Qwen4ExpRuntimeModel(target, backend, draft), $"qwen4exp {backend} dflash",
            tieTolerance: tieTolerance);
    }

    /// <summary>Logits of the trunk and of the head's prompt catch-up and two chained drafts.</summary>
    private static List<float[]> DraftTrace(ModelBase model)
    {
        var spec = Assert.IsAssignableFrom<TensorSharp.Runtime.Speculative.ISpeculativeTarget>(model);
        var head = Assert.IsAssignableFrom<TensorSharp.Runtime.Speculative.IDraftHead>(model);
        Assert.Equal(TensorSharp.Runtime.Speculative.DraftHeadKind.PerToken, head.DraftHeadKind);
        int width = spec.SpecFeatureSize, vocab = model.Config.VocabSize;
        int[] prompt = Enumerable.Range(0, 17).Select(i => 40 + (i * 11) % 150).ToArray();
        int n = prompt.Length;
        var rows = new List<float[]>();
        var hAll = new float[n * width];
        var logits = new float[vocab];
        model.ResetKVCache();
        spec.SpecForward(prompt, hAll, logits, false);
        rows.Add((float[])logits.Clone());
        // As the speculative executor commits a prompt: from position 0, row k the hidden state of the token before
        // tokens[k] (zeros before the first).
        head.DraftCatchUp(prompt, new float[width].Concat(hAll[..((n - 1) * width)]).ToArray(), 0);
        var draft = new float[vocab];
        var h1 = new float[width];
        head.DraftStep(ArgMax(logits), hAll[((n - 1) * width)..], n, draft, h1);
        rows.Add((float[])draft.Clone());
        var h2 = new float[width];
        head.DraftStep(ArgMax(draft), h1, n + 1, draft, h2);
        rows.Add((float[])draft.Clone());
        return rows;
    }

    private static int ArgMax(float[] v)
    {
        int best = 0;
        for (int i = 1; i < v.Length; i++) if (v[i] > v[best]) best = i;
        return best;
    }

    private static double[] Errors(float[][] expected, float[][] actual)
    {
        var errors = new double[expected.Length];
        for (int i = 0; i < expected.Length; i++)
        {
            double num = 0, den = 0;
            for (int j = 0; j < expected[i].Length; j++)
            {
                double d = expected[i][j] - actual[i][j];
                num += d * d;
                den += (double)expected[i][j] * expected[i][j];
            }
            errors[i] = Math.Sqrt(num / Math.Max(den, 1e-30));
        }
        return errors;
    }

    private static float[][] Run(Func<ModelBase> create, bool chunkedPrompt)
    {
        using ModelBase model = create();
        model.ResetKVCache();
        var rows = new List<float[]>();
        if (chunkedPrompt)
        {
            model.ForwardRefill(Prompt[..6]);
            rows.Add((float[])model.Forward(Prompt[6..]).Clone());
        }
        else
        {
            rows.Add((float[])model.ForwardRefill(Prompt).Clone());
        }
        foreach (int token in Decode)
            rows.Add((float[])model.Forward(new[] { token }).Clone());
        return rows.ToArray();
    }

    internal static void AssertClose(float[][] expected, float[][] actual, double tolerance, string label)
    {
        double[] errors = RowErrors(expected, actual);
        Assert.True(errors.All(e => e < tolerance), $"{label} relL2 per row: {string.Join(", ", errors.Select(e => e.ToString("E2")))}");
    }

    internal static double[] RowErrors(float[][] expected, float[][] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        var errors = new double[expected.Length];
        for (int i = 0; i < expected.Length; i++)
        {
            double num = 0, den = 0;
            for (int j = 0; j < expected[i].Length; j++)
            {
                double d = expected[i][j] - actual[i][j];
                num += d * d;
                den += (double)expected[i][j] * expected[i][j];
            }
            errors[i] = Math.Sqrt(num / Math.Max(den, 1e-30));
        }
        return errors;
    }
}

/// <summary>
/// The runtime's prompt chunks on Metal's prompt-width kernels (nodes of TensorSharp's own past 16 rows): a 66-row prompt is
/// wide enough for them and within the dense QSA budget of a top-k of 64 (67 cells). In the collection of the other tests that
/// count the kernels' passes.
/// </summary>
[Collection("MoeCpuOffloadConfig")]
public sealed class Qwen4ExpRuntimePromptKernelTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("q4e-prompt-kernels").FullName;
    private readonly ITestOutputHelper _output;

    public Qwen4ExpRuntimePromptKernelTests(ITestOutputHelper output) => _output = output;

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private static readonly int[] Prompt = Enumerable.Range(0, 66).Select(i => 3 + (i * 37) % 240).ToArray();
    private static readonly int[] Decode = { 41, 9, 130, 77 };

    private static float[][] Rows(ModelBase model, int firstChunk)
    {
        using (model)
        {
            model.ResetKVCache();
            var rows = new List<float[]>();
            if (firstChunk < Prompt.Length)
            {
                model.ForwardRefill(Prompt[..firstChunk]);
                rows.Add((float[])model.Forward(Prompt[firstChunk..]).Clone());
            }
            else
            {
                rows.Add((float[])model.ForwardRefill(Prompt).Clone());
            }
            foreach (int token in Decode)
                rows.Add((float[])model.Forward(new[] { token }).Clone());
            return rows.ToArray();
        }
    }

    /// <summary>The delta-net layers' mixer (GraphFusion.DeltaNetPrompt) on tsm_gdn_prompt or, where the GPU has the tensor API, on
    /// tsg_gdn_blocks, there with every half-layer's hyper-connection read and write and the dense products on tsg_step_rows:
    /// the same rows as the ops on Metal,
    /// in one chunk and in two of 33 rows, and as the managed runtime.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(66)]
    [InlineData(33)]
    public void PromptKernelsAnswerAsTheirOps(int firstChunk)
    {
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e.gguf"), indexerTopK: 64, qsa: true);
        int parts = GgmlMetalStepKernels.Parts;
        float[][] ops;
        using (var env = new NativeEnvScope())
        {
            env.Set("TS_METAL_GDN_PROMPT", "0");
            GgmlMetalStepKernels.Parts = 0;
            try
            {
                long none = GgmlBasicOps.TsmGdnPromptCount() + GgmlMetalStepKernels.Nodes;
                ops = Rows(new Qwen4ExpRuntimeModel(path, BackendType.GgmlMetal), firstChunk);
                Assert.Equal(none, GgmlBasicOps.TsmGdnPromptCount() + GgmlMetalStepKernels.Nodes);
            }
            finally
            {
                GgmlMetalStepKernels.Parts = parts;
            }
        }
        long gdnBefore = GgmlBasicOps.TsmGdnPromptCount(), nodesBefore = GgmlMetalStepKernels.Nodes;
        float[][] kernel = Rows(new Qwen4ExpRuntimeModel(path, BackendType.GgmlMetal), firstChunk);
        long layers = GgmlBasicOps.TsmGdnPromptCount() - gdnBefore, nodes = GgmlMetalStepKernels.Nodes - nodesBefore;
        float[][] managed = Rows(new Qwen4ExpRuntimeModel(path, BackendType.Cpu), firstChunk);
        _output.WriteLine($"gdn kernel layers {layers}, step-kernel nodes {nodes}; kernel vs ops {string.Join(" ", Qwen4ExpRuntimeTests.RowErrors(ops, kernel).Select(e => e.ToString("E1")))}; "
            + $"kernel vs managed {string.Join(" ", Qwen4ExpRuntimeTests.RowErrors(managed, kernel).Select(e => e.ToString("E1")))}");
        Assert.Equal(6 * (Prompt.Length / firstChunk), layers);   // the fixture's six delta-net layers, once a chunk
        Assert.True(!GgmlMetalStepKernels.Available || nodes >= 32 * (Prompt.Length / firstChunk), $"{nodes} nodes: eight layers' two half-layers read and write in every chunk");
        Qwen4ExpRuntimeTests.AssertClose(ops, kernel, 2e-3, "metal kernel vs ops");
        Qwen4ExpRuntimeTests.AssertClose(managed, kernel, 2e-2, "metal kernel vs managed");
    }

    /// <summary>A prompt chunk's attention reads its packed projection's blocks (the queries, keys and values of its prep and cache
    /// writes, the output gate) where the product put them (GraphCapabilities.PromptBlocksInPlace): the bits of the same steps over
    /// contiguous copies of the blocks, with QSA layers and with plain attention layers.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(BackendType.GgmlMetal, false)]
    [InlineData(BackendType.GgmlMetal, true)]
    public void PackedBlocksReadInPlaceAnswerAsTheirCopies(BackendType backend, bool qsa)
    {
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, $"q4e-blocks-{qsa}.gguf"), indexerTopK: 64, qsa: qsa);
        using IDisposable f16 = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        (float[][] Rows, long InPlace) Run(bool copies)
        {
            var model = new Qwen4ExpRuntimeModel(path, backend) { PromptBlockCopiesForTests = copies };
            return (Rows(model, Prompt.Length), model.PromptLayersInPlaceForTests);
        }
        var copied = Run(copies: true);
        var inPlace = Run(copies: false);
        Assert.Equal(0, copied.InPlace);
        Assert.Equal(2, inPlace.InPlace);   // the fixture's two attention layers in the prompt chunk (decode rows are read as before)
        for (int i = 0; i < copied.Rows.Length; i++)
            Assert.True(copied.Rows[i].AsSpan().SequenceEqual(inPlace.Rows[i]), $"step {i} differs from the one over copies");
    }

    /// <summary>A prompt chunk past the QSA budget attends only each row's chosen cells on TensorSharp's kernels: those of
    /// tsg_metal_prompt_attn.h on the tensor API, else tsm_qsa_attn where its window is wide enough (the test hook lowers that to
    /// the fixture's). The same rows as ggml's flash attention under the selection's mask. The kernels read an F16 cache, pinned
    /// for this test's models only.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [MetalKernelsInlineData(MetalKernels.PromptAttention, true, true)]
    [MetalKernelsInlineData(MetalKernels.PromptAttention, true, false)]
    [InlineData(false, false)]
    public void SelectedAttentionAnswersAsTheMaskedFlashAttention(bool tensorApi, bool ownPicks)
    {
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e-selected.gguf"), indexerTopK: 8, qsa: true);   // dense up to 11
        using IDisposable f16 = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        const int prompt = GgmlMetalStepKernels.PromptAttention, picks = GgmlMetalStepKernels.PromptPicks, others = GgmlMetalStepKernels.All & ~(prompt | picks);
        float[][] masked, selected;
        long passes;
        long Passes() => tensorApi ? GgmlMetalStepKernels.PromptAttentionNodes(chosenCells: true) : GgmlBasicOps.TsmQsaAttnCount();
        using (new MetalStepParts(others))
            masked = Rows(new Qwen4ExpRuntimeModel(path, BackendType.GgmlMetal), Prompt.Length);
        GgmlBasicOps.TsmQsaAttnSetMinCells(1);
        try
        {
            using var _ = new MetalStepParts(others | (tensorApi ? prompt : 0) | (ownPicks ? picks : 0));
            long before = Passes(), picked = GgmlMetalStepKernels.PromptPicksNodes;
            selected = Rows(new Qwen4ExpRuntimeModel(path, BackendType.GgmlMetal), Prompt.Length);
            passes = Passes() - before;
            Assert.Equal(ownPicks ? 2 : 0, GgmlMetalStepKernels.PromptPicksNodes - picked);
        }
        finally
        {
            GgmlBasicOps.TsmQsaAttnSetMinCells(0);
        }
        _output.WriteLine($"selected attention passes {passes}; vs the masked flash attention "
            + string.Join(" ", Qwen4ExpRuntimeTests.RowErrors(masked, selected).Select(e => e.ToString("E1"))));
        Assert.Equal(2, passes);   // the fixture's two QSA layers in the prompt chunk (decode rows take ggml's sparse path)
        Qwen4ExpRuntimeTests.AssertClose(masked, selected, 1e-3, "selected attention vs masked flash attention");   // 4.8e-5 measured (M5 Pro)
    }
}
