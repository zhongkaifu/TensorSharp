// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using TensorSharp;
using TensorSharp.Cuda;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// The paths DeepSeek V4.1 takes on the direct-CUDA executor (<see cref="CudaGraphExecutor"/>, docs/design/deepseek-unified.md
/// stage S5b): which regions its kernels serve and whether decode steps replay their recordings. The values themselves are held
/// to the frozen cuda lane by <see cref="DeepSeek41RuntimeGoldensTests"/>; these tests say which code computed them.
/// </summary>
public sealed class DeepSeekDirectCudaPathTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-dsv41-cuda-path-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    /// <summary>The Q8_0 V4.1 fixture (the cuda lane's frozen cases) on direct CUDA, exact prefill (no YOCO replay), on one device
    /// or over <paramref name="stages"/> whole-layer stages (a GPU each).</summary>
    private ModelBase Load(int stages = 1)
    {
        Directory.CreateDirectory(_dir);
        string path = DeepSeekGoldens.WriteFixture("v41", _dir);
        DeepSeek41RuntimeModel.YocoKeepForTests.Value = 0;
        try
        {
            return DeepSeek41Architecture.CreateRuntimeModel(path, BackendType.Cuda, layerSplitDegree: stages);
        }
        finally
        {
            DeepSeek41RuntimeModel.YocoKeepForTests.Value = null;
        }
    }

    private static int[] Tokens(int count) => DeepSeekGoldens.Tokens(count, 0x9E3779B9u);

    private static int ArgMax(float[] row)
    {
        int best = 0;
        for (int i = 1; i < row.Length; i++) if (row[i] > row[best]) best = i;
        return best;
    }

    /// <summary>
    /// Decode steps recorded as CUDA graphs and replayed equal the same steps run as their plans (advanced, not recorded), bit
    /// for bit: request "a" from a 100-token prompt over small raw rings (64-row ring steps) through the window (128), round
    /// the ring past several laps, past the ratio-1 sources' selection (513) and the candidate filter (521); a rewind of 10
    /// positions and the rows again; then "a" and "b" decoded together. The runtime's own band masks, which DeepSeek's
    /// attention never reads, no longer keep these steps from recording (StandardDecoderModel's SlidingFloorInWindow counts the
    /// masks the program reads); the family's masks follow the positions as refilled inputs, read on the device every replay.
    /// </summary>
    [CudaFact]
    public void RecordedDecodeStepsEqualTheirPlansAcrossWindowRingSelectionAndRewind()
    {
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(DeepSeekGoldens.CaseKvDtype);
        const int promptA = 100, promptB = 40, alone = 460, rewind = 10, together = 24;
        (List<float[]> Rows, int Advances, int Recordings, int Replays, int Unrecorded) Run(bool record)
        {
            StandardDecoderModel.RingGeometryForTests.Value = (64, 64);
            StandardDecoderModel model;
            try { model = (StandardDecoderModel)Load(); }
            finally { StandardDecoderModel.RingGeometryForTests.Value = null; }
            using (model)
            {
                int ring = model.RingCellsForTests(0);
                Assert.True(ring > 128 && 2 * ring < promptA + alone, $"a raw ring of {ring} cells (several laps expected)");
                model.DecodeCaptureDisabled = !record;
                var unified = (IUnifiedBatchModel)model;
                string[] ids = { "a", "b" };
                int[][] prompts = { DeepSeekGoldens.Tokens(promptA, 0x7F4A7C15u), DeepSeekGoldens.Tokens(promptB, 0x94D049BBu) };
                var next = new int[2];
                var lengths = new int[2];
                var fed = new List<int>[] { new(), new() };
                var rows = new List<float[]>();
                for (int s = 0; s < 2; s++)
                {
                    unified.EnsureSequenceSlot(ids[s], prompts[s].Length + alone + together + 16);
                    var logits = new float[1][];
                    Assert.True(unified.TryForwardUnified(new[] { ids[s] }, new[] { prompts[s] }, new[] { 0 }, logits));
                    rows.Add((float[])logits[0].Clone());
                    next[s] = ArgMax(logits[0]);
                    lengths[s] = prompts[s].Length;
                    fed[s].AddRange(prompts[s]);
                }
                void Decode(string[] which, int steps)
                {
                    for (int t = 0; t < steps; t++)
                    {
                        int[] seqs = Array.ConvertAll(which, id => Array.IndexOf(ids, id));
                        var logits = new float[seqs.Length][];
                        Assert.True(unified.TryForwardUnified(which, Array.ConvertAll(seqs, s => new[] { next[s] }),
                            Array.ConvertAll(seqs, s => lengths[s]), logits));
                        for (int i = 0; i < seqs.Length; i++)
                        {
                            rows.Add((float[])logits[i].Clone());
                            fed[seqs[i]].Add(next[seqs[i]]);
                            next[seqs[i]] = ArgMax(logits[i]);
                            lengths[seqs[i]]++;
                        }
                    }
                }
                Decode(new[] { "a" }, alone);
                // The rewind: 10 other rows from 10 positions back (the slot truncates its caches and compressor rings), then
                // decoding on from there.
                {
                    int at = lengths[0] - rewind;
                    int[] other = DeepSeekGoldens.Tokens(rewind, 0x2545F491u);
                    var logits = new float[1][];
                    Assert.True(unified.TryRewindSequenceState("a", at), $"the rewind of \"a\" to {at} was refused");
                    Assert.True(unified.TryForwardUnified(new[] { "a" }, new[] { other }, new[] { at }, logits));
                    rows.Add((float[])logits[0].Clone());
                    fed[0].RemoveRange(at, rewind);
                    fed[0].AddRange(other);
                    next[0] = ArgMax(logits[0]);
                }
                Decode(new[] { "a" }, 8);
                Decode(new[] { "a", "b" }, together);
                foreach (string id in ids) unified.ReleaseSequenceState(id);
                return (rows, model.DecodeAdvances, model.DecodeRecordings, model.RecordedDecodeReplays, model.SlidingWindowUnrecordedSteps);
            }
        }
        var plans = Run(record: false);
        var recorded = Run(record: true);
        output.WriteLine($"plans: {plans.Advances} advances, {plans.Recordings} recordings; recorded: {recorded.Advances} advances, " +
            $"{recorded.Recordings} recordings, {recorded.Replays} replays, {recorded.Unrecorded} steps unrecorded past the window");
        Assert.Equal(0, plans.Replays);
        Assert.Equal(0, recorded.Unrecorded);
        Assert.True(recorded.Replays >= alone / 2, $"{recorded.Replays} recorded decode steps replayed");
        Assert.Equal(plans.Rows.Count, recorded.Rows.Count);
        for (int i = 0; i < plans.Rows.Count; i++)
            Assert.True(plans.Rows[i].AsSpan().SequenceEqual(recorded.Rows[i]),
                $"row {i}: the recorded step's logits differ from its plan's (relL2 {MuseGlimmerGoldens.Distance(recorded.Rows[i], plans.Rows[i]).RelL2:E2})");
    }

    /// <summary>
    /// A lone prompt over two direct-CUDA stages (a GPU each) runs pipelined (wavefronts of chunks no wider than the rings' step:
    /// 256-row rings and chunks here, the 1017's 512 on the VMs) and answers bit for bit as the stages' steps one after another and
    /// as one device: a 1,025-token prompt (four 256-row chunks and the last row), then 8 decode steps. The prompt had never
    /// pipelined on direct CUDA (its chunk, the 2,048-row prompt step, was wider than the rings' 512-row step).
    /// </summary>
    [MultiCudaFact(2)]
    public void PipelinedPromptOverTwoGpusEqualsTheStagesStepByStepAndOneDevice()
    {
        using var kv = KvCacheDtypeConfig.ForCurrentFlowInTests(DeepSeekGoldens.CaseKvDtype);
        int[] t = DeepSeekGoldens.Tokens(1025 + 8, 0x2545F491u);
        List<float[]> Run(int stages, bool pipelined, out int pipelinedPrompts)
        {
            StandardDecoderModel.RingGeometryForTests.Value = (256, 256);
            StandardDecoderModel model;
            try { model = (StandardDecoderModel)Load(stages); }
            finally { StandardDecoderModel.RingGeometryForTests.Value = null; }
            using (model)
            {
                if (stages > 1) Assert.Equal(stages, model.Mesh.Stages);
                model.PromptChunkTokensForTests = 256;
                model.PipelinedPromptDisabledForTests = !pipelined;
                var unified = (IUnifiedBatchModel)model;
                unified.EnsureSequenceSlot("r", t.Length + 1);
                var rows = new List<float[]>();
                var logits = new float[1][];
                Assert.True(unified.TryForwardUnified(new[] { "r" }, new[] { t[..1025] }, new[] { 0 }, logits));
                rows.Add((float[])logits[0].Clone());
                for (int p = 1025; p < t.Length; p++)
                {
                    Assert.True(unified.TryForwardUnified(new[] { "r" }, new[] { new[] { t[p] } }, new[] { p }, logits));
                    rows.Add((float[])logits[0].Clone());
                }
                pipelinedPrompts = model.PipelinedSlotPrompts;
                return rows;
            }
        }
        List<float[]> one = Run(1, pipelined: false, out _);
        List<float[]> stepped = Run(2, pipelined: false, out int steppedPrompts);
        List<float[]> pipelinedRows = Run(2, pipelined: true, out int prompts);
        static double Worst(List<float[]> a, List<float[]> b) => Enumerable.Range(0, a.Count).Max(i => MuseGlimmerGoldens.Distance(a[i], b[i]).RelL2);
        output.WriteLine($"v41 cuda on 2 GPUs: the pipelined prompt ({prompts} prompts) vs the stages step by step: worst relL2 " +
            $"{Worst(pipelinedRows, stepped):E3}; the stages vs one device {Worst(stepped, one):E3}; {one.Count} outputs");
        Assert.True(prompts > 0 && steppedPrompts == 0, "the prompt did not run pipelined (or the stepped arm did)");
        for (int i = 0; i < stepped.Count; i++)
        {
            Assert.True(stepped[i].AsSpan().SequenceEqual(pipelinedRows[i]), $"output {i}: the pipelined prompt answers " +
                $"{MuseGlimmerGoldens.Distance(pipelinedRows[i], stepped[i]).RelL2:E3} from the stages step by step");
            Assert.True(stepped[i].AsSpan().SequenceEqual(one[i]), $"output {i}: two stages answer " +
                $"{MuseGlimmerGoldens.Distance(stepped[i], one[i]).RelL2:E3} from one device");
        }
    }

    /// <summary>
    /// Several requests' prompts in one slot step over two direct-CUDA stages (the server's even share of its step among concurrent
    /// prompts) run as one pipeline of each prompt's own 256-row chunks, then one step of the prompts' last rows beside a decoding
    /// request's row, and every request answers as served alone (each prompt pipelined alone, every row a step of its own), bit
    /// for bit: prompts of 1,025 and 700 tokens beside a decoding request, then 4 decode steps of all three. The step had run as
    /// one step through the stages one after another (V4.1 over four A40s, eight ~3.3K-token prompts at once: 346 tok/s of
    /// prompt against the legacy's 485).
    /// </summary>
    [MultiCudaFact(2)]
    public void PipelinedPromptsOfSeveralRequestsOverTwoGpusAnswerAsEachRequestAlone()
    {
        using var kv = KvCacheDtypeConfig.ForCurrentFlowInTests(DeepSeekGoldens.CaseKvDtype);
        int[] a = DeepSeekGoldens.Tokens(1025, 0x2545F491u), b = DeepSeekGoldens.Tokens(700, 0x9E3779B9u), c = DeepSeekGoldens.Tokens(40, 0x7F4A7C15u);
        int[][] fed = Enumerable.Range(0, 3).Select(r => DeepSeekGoldens.Tokens(5, 0x165667B1u + (uint)r * 131u)).ToArray();
        (List<float[]> Rows, int Prompts, int MultiSteps) Serve(bool together)
        {
            StandardDecoderModel.RingGeometryForTests.Value = (256, 256);
            StandardDecoderModel model;
            try { model = (StandardDecoderModel)Load(2); }
            finally { StandardDecoderModel.RingGeometryForTests.Value = null; }
            using (model)
            {
                Assert.Equal(2, model.Mesh.Stages);
                model.PromptChunkTokensForTests = 256;
                var unified = (IUnifiedBatchModel)model;
                string[] ids = { "a", "b", "c" };
                foreach (string id in ids) unified.EnsureSequenceSlot(id, a.Length + 8);
                var one = new float[1][];
                Assert.True(unified.TryForwardUnified(new[] { "c" }, new[] { c }, new[] { 0 }, one));
                var rows = new List<float[]>();
                int[] at = { 0, 0, c.Length };
                int[][] first = { a, b, new[] { fed[2][4] } };
                void Step(int[][] chunks)
                {
                    if (together)
                    {
                        var logits = new float[3][];
                        Assert.True(unified.TryForwardUnified(ids, chunks, (int[])at.Clone(), logits));
                        rows.AddRange(logits.Select(l => (float[])l.Clone()));
                    }
                    else
                        for (int r = 0; r < 3; r++)
                        {
                            Assert.True(unified.TryForwardUnified(new[] { ids[r] }, new[] { chunks[r] }, new[] { at[r] }, one));
                            rows.Add((float[])one[0].Clone());
                        }
                    for (int r = 0; r < 3; r++) at[r] += chunks[r].Length;
                }
                Step(first);
                for (int k = 0; k < 4; k++) Step(Enumerable.Range(0, 3).Select(r => new[] { fed[r][k] }).ToArray());
                return (rows, model.PipelinedSlotPrompts, model.PipelinedMultiPromptSteps);
            }
        }
        var alone = Serve(together: false);
        var together = Serve(together: true);
        int bitEqual = Enumerable.Range(0, alone.Rows.Count).Count(i => alone.Rows[i].AsSpan().SequenceEqual(together.Rows[i]));
        double worst = Enumerable.Range(0, alone.Rows.Count).Max(i => MuseGlimmerGoldens.Distance(alone.Rows[i], together.Rows[i]).RelL2);
        output.WriteLine($"v41 cuda on 2 GPUs: two prompts beside a decode row pipelined in one step ({together.MultiSteps} steps, {together.Prompts} " +
            $"prompts) vs each request alone ({alone.Prompts} prompts): {bitEqual}/{alone.Rows.Count} outputs bit-equal, worst relL2 {worst:E3}");
        Assert.Equal(2, alone.Prompts);
        Assert.Equal(2, together.Prompts);
        Assert.Equal(1, together.MultiSteps);
        for (int i = 0; i < alone.Rows.Count; i++)
            Assert.True(alone.Rows[i].AsSpan().SequenceEqual(together.Rows[i]), $"output {i} (request {"abc"[i % 3]}): together " +
                $"{MuseGlimmerGoldens.Distance(alone.Rows[i], together.Rows[i]).RelL2:E3} from alone");
    }

    /// <summary>
    /// A long decode on direct CUDA stays as close to the managed executor's as ggml_cuda's does: a 600-token prompt, then 1,200
    /// teacher-fed decode steps, exact prefill. Each executor's logits against the managed executor's, the median relative L2 a
    /// window of 100 steps printed per executor; direct CUDA's no window further than three times ggml_cuda's (and 1e-2). The
    /// real model's paired NLL on cuda_ls4 had parted from the legacy's as decode went on (20 windows of 4,608: a 2,303-token
    /// prompt, then 2,304 decode steps; the per-token NLL gap 0 over the first 256 steps, +0.16 past 1,000; ggml_cuda's runtime 0).
    /// The ggml_cuda arm is the yardstick, so the test runs where the process pins ggml_cuda: under another pin it had no
    /// yardstick and held direct CUDA to 1e-2 alone (the fixture's long decode reaches 2.7e-2 on every executor).
    /// </summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void ALongDecodeStaysWithTheOtherExecutors()
    {
        Assert.Null(TestGates.CudaSkip);
        using var kv = KvCacheDtypeConfig.ForCurrentFlowInTests(DeepSeekGoldens.CaseKvDtype);
        const int window = 100;
        List<float[]> managed = LongDecode(BackendType.Cpu), cuda = LongDecode(BackendType.Cuda), ggml = LongDecode(BackendType.GgmlCuda);
        double worstRatio = 0, worstCuda = 0;
        for (int from = 0; from < managed.Count; from += window)
        {
            int to = Math.Min(managed.Count, from + window);
            double c = Median(Enumerable.Range(from, to - from).Select(i => MuseGlimmerGoldens.Distance(managed[i], cuda[i]).RelL2));
            double g = Median(Enumerable.Range(from, to - from).Select(i => MuseGlimmerGoldens.Distance(managed[i], ggml[i]).RelL2));
            output.WriteLine($"steps {from,5}-{to - 1,5}: cuda vs managed {c:E2}, ggml_cuda vs managed {g:E2}");
            worstCuda = Math.Max(worstCuda, c);
            worstRatio = Math.Max(worstRatio, c / Math.Max(g, 1e-6));
        }
        Assert.True(worstCuda <= 1e-2 || worstRatio <= 3,
            $"direct CUDA's long decode parts from the managed executor's: worst window median {worstCuda:E2}, {worstRatio:F1}x ggml_cuda's");
    }

    private static double Median(IEnumerable<double> v)
    {
        double[] c = v.ToArray();
        Array.Sort(c);
        return c[c.Length / 2];
    }

    /// <summary><see cref="ALongDecodeStaysWithTheOtherExecutors"/>'s script (a 600-token prompt, then 1,199 teacher-fed decode
    /// steps, exact prefill) on <paramref name="backend"/>, with <paramref name="configure"/> applied to the model first. With
    /// <paramref name="promptChunk"/> the prompt is a refill in chunks of that many rows (pipelined over stages), else one forward;
    /// <paramref name="afterPrompt"/> sees the model after its prompt.</summary>
    private List<float[]> LongDecode(BackendType backend, Action<StandardDecoderModel> configure = null, int? alignment = null, int stages = 1,
        int prompt = 600, int steps = 1200, int? promptChunk = null, Action<StandardDecoderModel> afterPrompt = null)
    {
        int[] t = DeepSeekGoldens.Tokens(prompt + steps, 0x51ED270Bu);
        Directory.CreateDirectory(_dir);
        string path = DeepSeekGoldens.WriteFixture("v41", _dir);
        DeepSeek41RuntimeModel.YocoKeepForTests.Value = 0;
        DeepSeek4RuntimeModel.CompressedRowAlignmentForTests.Value = alignment;
        ModelBase model;
        try { model = DeepSeek41Architecture.CreateRuntimeModel(path, backend, layerSplitDegree: stages); }
        finally
        {
            DeepSeek41RuntimeModel.YocoKeepForTests.Value = null;
            DeepSeek4RuntimeModel.CompressedRowAlignmentForTests.Value = null;
        }
        using (model)
        {
            configure?.Invoke((StandardDecoderModel)model);
            model.ResetKVCache();
            if (promptChunk != null) ((StandardDecoderModel)model).PromptChunkTokensForTests = promptChunk;
            var rows = new List<float[]> { (float[])(promptChunk != null ? model.ForwardRefill(t[..prompt]) : model.Forward(t[..prompt])).Clone() };
            afterPrompt?.Invoke((StandardDecoderModel)model);
            for (int p = prompt; p < t.Length - 1; p++) rows.Add((float[])model.Forward(new[] { t[p] }).Clone());
            return rows;
        }
    }

    private static List<float[]> _managedLongDecode;

    /// <summary>
    /// The long decode over two direct-CUDA stages (a GPU each: the real model's NLL ran over four) answers as one device, bit for
    /// bit, at every decode step: a stage's recorded steps replay over the carried indexer queries, the pooled candidate scores
    /// and the KV-source mirrors the stage before handed on at that step. A 600-token prompt and 1,200 steps, and the real
    /// model's NLL windows' shape to the fixture's 4,096-token context (a 2,303-token prompt, then 1,792 steps to position 4,095); each against the managed
    /// executor's too (window medians printed).
    /// </summary>
    [MultiCudaTheory(2)]
    [InlineData(600, 1200)]
    [InlineData(2303, 1792)]
    public void ALongDecodeOverTwoCudaStagesIsOneDevice(int prompt, int steps) => LongDecodeOverStages(2, prompt, steps);

    /// <summary>The same over three direct-CUDA stages, where V4.1's KV sources have readers on a later stage (the fixture's
    /// sources 1 and 3: the later stages keep mirrors of their compressed and indexer rows, written from the rows the stage
    /// before hands on at every step, as the 1017's sources 8 and 20 are over four A40s).</summary>
    [MultiCudaTheory(3)]
    [InlineData(600, 1200)]
    [InlineData(2303, 1792)]
    public void ALongDecodeOverThreeCudaStagesIsOneDevice(int prompt, int steps) => LongDecodeOverStages(3, prompt, steps);

    /// <summary>The prompt's chunk rows in <see cref="LongDecodeOverStages"/>: a long plain forward over local stages pipelines its
    /// chunks (as a refill does), and DeepSeek V4.1's chunks read the FP4-rounded rows the chunks before them cached, so a prompt
    /// answers by its chunks. Every placement takes the prompt in the same chunks; one device in one forward would be another
    /// prompt (relL2 ~2e-2 against the chunked one, the distance one device keeps from the managed executor).</summary>
    private const int LongDecodePromptChunk = 512;

    private void LongDecodeOverStages(int stages, int prompt, int steps)
    {
        using var kv = KvCacheDtypeConfig.ForCurrentFlowInTests(DeepSeekGoldens.CaseKvDtype);
        int wavefronts = 0;
        List<float[]> one = LongDecode(BackendType.Cuda, prompt: prompt, steps: steps, promptChunk: LongDecodePromptChunk),
            two = LongDecode(BackendType.Cuda, stages: stages, prompt: prompt, steps: steps, promptChunk: LongDecodePromptChunk,
                afterPrompt: m => wavefronts = m.PipelinedWavefronts);
        List<float[]> managed = LongDecode(BackendType.Cpu, prompt: prompt, steps: steps, promptChunk: LongDecodePromptChunk);
        Assert.True(wavefronts > 0, $"the prompt over {stages} stages did not pipeline");
        int first = Enumerable.Range(0, one.Count).FirstOrDefault(i => !one[i].AsSpan().SequenceEqual(two[i]), -1);
        var line = new List<string>();
        for (int from = 0; from < one.Count; from += 256)
        {
            int to = Math.Min(one.Count, from + 256);
            line.Add($"{Median(Enumerable.Range(from, to - from).Select(i => MuseGlimmerGoldens.Distance(one[i], two[i]).RelL2)):E1}/" +
                $"{Median(Enumerable.Range(from, to - from).Select(i => MuseGlimmerGoldens.Distance(managed[i], one[i]).RelL2)):E1}/" +
                $"{Median(Enumerable.Range(from, to - from).Select(i => MuseGlimmerGoldens.Distance(managed[i], two[i]).RelL2)):E1}");
        }
        output.WriteLine($"prompt {prompt}, {steps} steps: {stages} stages vs one device / one device vs managed / {stages} stages vs managed, window " +
            $"medians of 256 steps: {string.Join(" ", line)}; first output apart: {first}");
        Assert.True(first < 0, $"{stages} stages part from one device at output {first} (prompt = 0, then decode steps)");
    }

    /// <summary>
    /// A short plain prompt over direct-CUDA stages pipelines in 256-row chunks, the legacy engine's micro-batches: in the 512-row
    /// chunks of longer prompts a 512-token prompt was one chunk, its stages one after another (458 tok/s over four A40s
    /// against the legacy's 598, which overlapped its 256-row micro-batches across the GPUs). The 600-token prompt's 599 rows
    /// before its last take three chunks over two stages, and it answers as one device taking the same chunks, bit for bit.
    /// </summary>
    [MultiCudaFact(2)]
    public void AShortPromptOverCudaStagesPipelinesInNarrowChunks()
    {
        using var kv = KvCacheDtypeConfig.ForCurrentFlowInTests(DeepSeekGoldens.CaseKvDtype);
        const int prompt = 600, steps = 32;
        Assert.True(prompt < DeepSeek4RuntimeModel.DirectCudaWideReplayRows && prompt < DeepSeek4RuntimeModel.DirectCudaWidePromptRows);
        int wavefronts = 0;
        List<float[]> two = LongDecode(BackendType.Cuda, stages: 2, prompt: prompt, steps: steps, afterPrompt: m => wavefronts = m.PipelinedWavefronts),
            one = LongDecode(BackendType.Cuda, prompt: prompt, steps: steps, promptChunk: 256);
        Assert.Equal(3 + 2 - 1, wavefronts);
        int first = Enumerable.Range(0, one.Count).FirstOrDefault(i => !one[i].AsSpan().SequenceEqual(two[i]), -1);
        Assert.True(first < 0, $"two stages part from one device at output {first} (prompt = 0, then decode steps)");
    }

    public static TheoryData<string> LongDecodeSeams => new()
    {
        // The direct-CUDA decode changes first (the real model's drift starts ~256 decode steps in): the decode gather (95a7343e),
        // 256-row compressed buckets, the listed sink attention, the one-row q8_1 decode products; then every other served path.
        "none", "DecodeGather", "Alignment16", "ListedSinkAttention", "Q81DecodeRows", "DecodeCapture", "RouterExperts", "ExactRows", "GroupedProducts",
        "RingAttention", "SequenceWindows", "CapacityWindows", "MoeSelectRegion", "SequenceAttentionRegions",
    };

    /// <summary>Diagnosis of <see cref="ALongDecodeStaysWithTheOtherExecutors"/>: the long decode on direct CUDA with one of its
    /// served paths off (the path's ops instead), each window's median relative L2 from the managed executor printed.</summary>
    [CudaTheory]
    [MemberData(nameof(LongDecodeSeams))]
    public void ALongDecodeOnDirectCudaWithAServedPathOff(string seam)
    {
        using var kv = KvCacheDtypeConfig.ForCurrentFlowInTests(DeepSeekGoldens.CaseKvDtype);
        _managedLongDecode ??= LongDecode(BackendType.Cpu);
        List<float[]> cuda = LongDecode(BackendType.Cuda, m =>
        {
            var e = (CudaGraphExecutor)m.GraphExecutorForTests;
            switch (seam)
            {
                case "DecodeGather": ((DeepSeek4RuntimeModel)m).DecodeGatherDisabledForTests = true; break;
                case "Q81DecodeRows": e.ExactRowsQuantizedDisabledForTests = true; break;
                case "DecodeCapture": e.DecodeCaptureDisabledForTests = true; break;
                case "ListedSinkAttention": e.ListedSinkAttentionDisabledForTests = true; break;
                case "RouterExperts": e.RouterExpertsDisabledForTests = true; break;
                case "ExactRows": e.ExactRowsDisabledForTests = true; break;
                case "GroupedProducts": e.GroupedProductsDisabledForTests = true; break;
                case "RingAttention": e.RingAttentionDisabledForTests = true; break;
                case "SequenceWindows": e.SequenceWindowsDisabledForTests = true; break;
                case "CapacityWindows": m.CapacityWindowsDisabledForTests = true; break;
                case "MoeSelectRegion": m.MoeSelectRegionDisabledForTests = true; break;
                case "SequenceAttentionRegions": m.SequenceAttentionRegionsDisabledForTests = true; break;
            }
        }, seam == "Alignment16" ? 16 : null);
        var line = new List<string>();
        for (int from = 0; from < cuda.Count; from += 200)
        {
            int to = Math.Min(cuda.Count, from + 200);
            line.Add(Median(Enumerable.Range(from, to - from).Select(i => MuseGlimmerGoldens.Distance(_managedLongDecode[i], cuda[i]).RelL2)).ToString("E1", System.Globalization.CultureInfo.InvariantCulture));
        }
        output.WriteLine($"{seam} off: cuda vs managed, window medians of 200 steps: {string.Join(" ", line)}");
        Assert.All(cuda, r => Assert.True(float.IsFinite(r[0])));
    }

    /// <summary>
    /// A 200-token prompt and 24 decode steps: every MoE layer's sqrt-softplus router and clamped experts run on the direct
    /// engine's selection and expert kernels in the prompt and in the decode steps, the grouped output LoRA runs as one grouped
    /// product (CudaGraphExecutor.GroupedWeightProduct: no chain of joins), and decode steps after the first of a shape replay
    /// their recordings.
    /// </summary>
    [CudaFact]
    public void RoutedExpertsRunOnTheEngineKernelsAndDecodeStepsReplay()
    {
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(DeepSeekGoldens.CaseKvDtype);
        using ModelBase model = Load();
        var runtime = (StandardDecoderModel)model;
        var executor = Assert.IsType<CudaGraphExecutor>(runtime.GraphExecutorForTests);
        int[] tokens = Tokens(200 + 24);
        model.ResetKVCache();
        model.Forward(tokens[..200]);
        long promptRegions = executor.RouterExpertCalls, promptGrouped = executor.GroupedProducts;
        int recordings = runtime.DecodeRecordings, replays = runtime.RecordedDecodeReplays;
        for (int p = 200; p < tokens.Length; p++) model.Forward(new[] { tokens[p] });
        long decodeRegions = executor.RouterExpertCalls - promptRegions, decodeGrouped = executor.GroupedProducts - promptGrouped;
        int newRecordings = runtime.DecodeRecordings - recordings, newReplays = runtime.RecordedDecodeReplays - replays;
        output.WriteLine($"router regions served {promptRegions} in the prompt, {decodeRegions} in 24 decode steps (replays run no " +
            $"region code); grouped output products {promptGrouped} in the prompt, {decodeGrouped} in the decode steps; decode recordings " +
            $"{newRecordings}, replays {newReplays}");
        Assert.True(promptGrouped > 0 && decodeGrouped > 0, "the grouped output LoRA did not run as one grouped product");
        Assert.True(promptRegions > 0, "the prompt's routed experts ran as the region's ops");
        Assert.True(decodeRegions > 0, "the decode steps' routed experts ran as the region's ops");
        Assert.True(newReplays > 0, $"no decode step replayed a recording ({newRecordings} recordings)");
    }

    /// <summary>
    /// The router regions on the engine's kernels against the same regions' ops (the reference: the IR's sqrt-softplus chain,
    /// TopK, the routes read back, each expert's product), over the frozen <c>v41/decode</c> case's script (a 200-token prompt
    /// and 8 decode steps): each path's distance from the frozen legacy cuda lane printed per output, the kernels' median no
    /// further from it than the ops' (x1.25) and none of their outputs past the goldens' 0.6 from the ops'. V4.1's cache
    /// rounding turns the last bits of any product into bin flips, so the two paths part by about 1e-2 on this fixture.
    /// </summary>
    [CudaFact]
    public void RouterRegionsMatchTheirOps()
    {
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(DeepSeekGoldens.CaseKvDtype);
        DeepSeekGoldens.Case frozen = DeepSeekGoldens.Find("v41/decode", DeepSeekGoldens.LaneKey(BackendType.Cuda));
        Assert.True(frozen != null, "no frozen v41/decode case on the cuda lane");
        float[][] Run(bool served)
        {
            using ModelBase model = Load();
            var executor = Assert.IsType<CudaGraphExecutor>(((StandardDecoderModel)model).GraphExecutorForTests);
            executor.RouterExpertsDisabledForTests = !served;
            int[] tokens = Tokens(200 + DeepSeekGoldens.DecodeSteps);
            model.ResetKVCache();
            var outputs = new List<float[]> { (float[])model.Forward(tokens[..200]).Clone() };
            for (int p = 200; p < tokens.Length; p++) outputs.Add((float[])model.Forward(new[] { tokens[p] }).Clone());
            Assert.True(served == executor.RouterExpertCalls > 0, $"{executor.RouterExpertCalls} router regions served");
            return outputs.ToArray();
        }
        float[][] ops = Run(served: false), kernels = Run(served: true);
        Assert.Equal(frozen.Outputs.Length, ops.Length);
        static double Median(double[] v)
        {
            var c = (double[])v.Clone();
            Array.Sort(c);
            return c[c.Length / 2];
        }
        var between = new double[ops.Length];
        var opsToLegacy = new double[ops.Length];
        var kernelsToLegacy = new double[ops.Length];
        for (int i = 0; i < ops.Length; i++)
        {
            Assert.All(kernels[i], v => Assert.True(float.IsFinite(v), $"output {i}: a non-finite logit"));
            between[i] = MuseGlimmerGoldens.Distance(ops[i], kernels[i]).RelL2;
            opsToLegacy[i] = MuseGlimmerGoldens.Distance(frozen.Outputs[i].Values, ops[i]).RelL2;
            kernelsToLegacy[i] = MuseGlimmerGoldens.Distance(frozen.Outputs[i].Values, kernels[i]).RelL2;
        }
        string Row(double[] v) => string.Join(" ", Array.ConvertAll(v, x => x.ToString("E1", System.Globalization.CultureInfo.InvariantCulture)));
        output.WriteLine($"kernels vs ops relL2: {Row(between)}");
        output.WriteLine($"ops vs frozen legacy cuda: {Row(opsToLegacy)} (median {Median(opsToLegacy):E3})");
        output.WriteLine($"kernels vs frozen legacy cuda: {Row(kernelsToLegacy)} (median {Median(kernelsToLegacy):E3})");
        Assert.True(Median(kernelsToLegacy) <= 1.25 * Math.Max(Median(opsToLegacy), 1e-3),
            $"the router kernels sit further from the legacy (median {Median(kernelsToLegacy):E3}) than the region's ops ({Median(opsToLegacy):E3})");
        double worst = 0;
        foreach (double d in between) worst = Math.Max(worst, d);
        Assert.True(worst <= 0.6, $"the router kernels part from the region's ops by {worst:E3} at an output");
    }
    /// <summary>
    /// Batched == alone on direct CUDA, bit for bit, as the legacy direct-CUDA engine is (its frozen chunking spread is 0): the
    /// first request's logits with 2, 4 and 8 requests a step against the request served alone, exact prefill, on the paths the
    /// lane holds to it (S5b decision (1)(b)): (a) each request's long prompt prefilled alone, then 8 decode steps of all of them
    /// together (decode rows on the one-row kernels, ExactRows float products); (b) short prompts batched into one step of at most
    /// 512 rows (int8 MMQ for every Q8_0 product), then the decode steps. A step of several requests' prompts past 512 rows is
    /// exempt (the shared routing takes dequant + F16 GEMM there, as the legacy does for its real weights' Q6_K / Q5_K).
    /// </summary>
    [CudaFact]
    public void BatchedRequestsAnswerAsTheRequestAlone()
    {
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(DeepSeekGoldens.CaseKvDtype);
        const int steps = 8;
        using var model = (StandardDecoderModel)Load();
        var unified = (IUnifiedBatchModel)model;
        int run = 0;
        List<float[]> Serve(int width, int promptLength, bool promptsTogether)
        {
            run++;
            var ids = new string[width];
            var prompts = new int[width][];
            var fed = new int[width][];
            for (int i = 0; i < width; i++)
            {
                ids[i] = $"w{width}-{run}-{i}";
                prompts[i] = DeepSeekGoldens.Tokens(promptLength + 3 * i, 0x7F4A7C15u + (uint)i * 31u);
                fed[i] = DeepSeekGoldens.Tokens(steps, 0x165667B1u + (uint)i * 131u);
                unified.EnsureSequenceSlot(ids[i], promptLength + 3 * width + steps + 1);
            }
            var rows = new List<float[]>();
            var logits = new float[width][];
            if (promptsTogether)
                Assert.True(unified.TryForwardUnified(ids, prompts, new int[width], logits));
            else
                for (int i = 0; i < width; i++)
                {
                    var one = new float[1][];
                    Assert.True(unified.TryForwardUnified(new[] { ids[i] }, new[] { prompts[i] }, new[] { 0 }, one));
                    if (i == 0) logits[0] = (float[])one[0].Clone();
                }
            rows.Add((float[])logits[0].Clone());
            for (int k = 0; k < steps; k++)
            {
                var step = new int[width][];
                var starts = new int[width];
                for (int m = 0; m < width; m++)
                {
                    step[m] = new[] { fed[m][k] };
                    starts[m] = prompts[m].Length + k;
                }
                Assert.True(unified.TryForwardUnified(ids, step, starts, logits));
                rows.Add((float[])logits[0].Clone());
            }
            foreach (string id in ids) unified.ReleaseSequenceState(id);
            return rows;
        }
        var executor = Assert.IsType<CudaGraphExecutor>(model.GraphExecutorForTests);
        long quantized = executor.ExactRowsQuantizedProducts;
        foreach (var (label, promptLength, together, widths) in new[]
        {
            ("long prompts alone, decode together", DeepSeekGoldens.LongPrompt("v41"), false, new[] { 2, 4, 8 }),
            ("short prompts in one step of at most 512 rows", 48, true, new[] { 2, 4, 8 }),
        })
        {
            List<float[]> alone = Serve(1, promptLength, together);
            foreach (int width in widths)
            {
                List<float[]> batched = Serve(width, promptLength, together);
                double worst = 0;
                int bitEqual = 0;
                var line = new System.Text.StringBuilder();
                for (int i = 0; i < alone.Count; i++)
                {
                    double d = MuseGlimmerGoldens.Distance(batched[i], alone[i]).RelL2;
                    worst = Math.Max(worst, d);
                    if (batched[i].AsSpan().SequenceEqual(alone[i])) bitEqual++;
                    line.Append(System.FormattableString.Invariant($" {d:E1}"));
                }
                output.WriteLine($"v41 cuda, {label}: {width} requests a step vs alone: worst relL2 {worst:E3}, {bitEqual} of {alone.Count} bit-equal; per output{line}");
                Assert.True(bitEqual == alone.Count, $"{label}: {width} requests a step answer {worst:E3} from the request alone ({bitEqual} of {alone.Count} bit-equal)");
            }
        }
        output.WriteLine($"Q8_0 / Q6_K decode rows on the one-row q8_1 kernels: {executor.ExactRowsQuantizedProducts - quantized} products");
        Assert.True(executor.ExactRowsQuantizedProducts > quantized, "no decode product took the one-row q8_1 kernels");
    }
}
