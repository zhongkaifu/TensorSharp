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
using TensorSharp.Models;
using TensorSharp.Runtime.Speculative;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// The shared decoder's FP4 (NVFP4 and MXFP4) products in decode-size steps on the pinned GGML backend: a step of up to
/// <see cref="StandardDecoderModel.SmallChunkRows"/> rows a sequence takes 8-bit activations on ggml_cuda whatever
/// <c>--nvfp4-prompt-activations</c> says (the rule itself: Nvfp4PromptActivationsTests).
/// </summary>
public sealed class Fp4VerifyWindowTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("fp4-verify-window").FullName;

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    /// <summary>FP4 weights on the shared decoder runtime: LFM3's NVFP4 and MXFP4 feed-forwards (plain products) and gpt-oss's
    /// MXFP4 routed experts (expert-indexed products; GptOssRuntimeTests' "mxfp4" file).</summary>
    public static TheoryData<string> Fp4Fixtures() => new() { "lfm3-nvfp4", "lfm3-mxfp4", "gpt-oss-mxfp4" };

    private StandardDecoderModel CreateFp4(string fixture, BackendType backend)
    {
        string path = Path.Combine(_dir, fixture + ".gguf");
        const SyntheticGguf.GgmlType q8 = SyntheticGguf.GgmlType.Q8_0;
        if (!File.Exists(path))
            _ = fixture switch
            {
                "lfm3-nvfp4" => new Lfm3SyntheticModelBuilder { WeightType = q8, Nvfp4Ffn = true, UntiedOutput = true }.Write(path),
                "lfm3-mxfp4" => new Lfm3SyntheticModelBuilder { WeightType = q8, Mxfp4Ffn = true, UntiedOutput = true }.Write(path),
                "gpt-oss-mxfp4" => GptOssSyntheticModelBuilder.SensitiveSinks().Write(path),
                _ => throw new ArgumentOutOfRangeException(nameof(fixture)),
            };
        return fixture.StartsWith("lfm3", StringComparison.Ordinal)
            ? new Lfm3RuntimeModel(path, backend)
            : new GptOssRuntimeModel(path, backend);
    }

    /// <summary>
    /// A verify window wider than ggml-cuda's matvec (8 rows) takes the decode rows' 8-bit activations on its FP4 products, so
    /// speculation stays lossless: with plain decoding's own tokens as drafts, 12 a window, the first window's 13 rows are the
    /// one-row decode steps' of the same positions, and the speculative stream is plain decoding's (it may part only at a near
    /// tie, as every GPU lane's rows round apart by their step's rows). On a GPU with FP4 tensor cores (CC 12.x) ggml-cuda runs
    /// a product of more than 8 rows on the weight's own FP4 activations (W4A4) unless asked for 8-bit ones; the shared decoder
    /// asks for them on steps of up to 16 rows a sequence (StandardDecoderModel.DecodeRowsTakeQ8Fp4Activations).
    /// <para>
    /// These small random networks amplify rounding: 8-bit activations alone (the managed backend's rows against the model's
    /// exact arithmetic: the floor) move a row by 3e-2 to 5e-2 at most positions, and by up to 0.84 where a near tie of the
    /// routing flips. On the 8-bit routes a window's rows sit from the decode rows about as far or closer: the median over
    /// the window 0.62 to 0.89 times the floor's median on ggml_cuda (A40; RTX PRO 4000 Blackwell with 8-bit MXFP4
    /// activations), 0.08 to 0.17 on ggml_vulkan. The bound is twice the floor's median. On Blackwell's W4A4 route the MXFP4
    /// files' 13-row windows sat 8 to 14 times the floor's median from the decode rows (0.29 to 1.0 relative L2 a row) and
    /// accepted 1 of 12 drafts.
    /// </para>
    /// </summary>
    [Theory]
    [MemberData(nameof(Fp4Fixtures))]
    public void AVerifyWindowPastTheMatvecRowsGivesTheDecodeRowsOfItsPositions(string fixture)
    {
        using var f32 = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        BackendType backend = TestGates.PinnedGgmlBackend;
        const int drafts = 12, maxNew = 24;
        // GPU lanes' rows round apart by their step's rows on the 8-bit route too: a speculative stream may part from plain
        // decoding where plain's top two are this close (a share of the top logit). ggml_cuda: streams of the gpt-oss file
        // parted at 6.7e-2 on 5-row windows (RTX PRO 4000 Blackwell), as GptOssRuntimeTests allows.
        double tieTolerance = backend == BackendType.GgmlCuda ? 0.1 : 1e-2;
        int[] prompt = Enumerable.Range(0, 21).Select(i => 40 + i % 6).ToArray();   // SpeculativeRuntimeChecks' prompt

        // Plain greedy: the prompt row, then one-row decode steps.
        var tokens = new List<int>();
        var rows = new List<float[]>();
        using (StandardDecoderModel plain = CreateFp4(fixture, backend))
        {
            float[] logits = plain.ForwardRefill(prompt);
            for (int i = 0; i < maxNew; i++)
            {
                rows.Add((float[])logits.Clone());
                tokens.Add(Argmax(logits));
                logits = plain.Forward(new[] { tokens[^1] });
            }
        }
        // The 8-bit floor on the same stream: the managed backend's rows (it rounds every block-format product's activations to
        // 8 bits) against its exact arithmetic.
        List<float[]> Managed(bool exact)
        {
            using StandardDecoderModel m = CreateFp4(fixture, BackendType.Cpu);
            m.FloatProductsForTests = exact;
            var r = new List<float[]> { (float[])m.ForwardRefill(prompt).Clone() };
            for (int i = 0; i + 1 < maxNew; i++) r.Add((float[])m.Forward(new[] { tokens[i] }).Clone());
            return r;
        }
        List<float[]> managed = Managed(exact: false), exactRows = Managed(exact: true);

        float[] window = null;
        int accepted = -1;
        using StandardDecoderModel model = CreateFp4(fixture, backend);
        var decoder = new SpeculativeDecoder((ISpeculativeTarget)model, new KnownStream(prompt.Concat(tokens).ToArray(), drafts))
            { AdaptiveSpeculation = false };
        decoder.VerifyObserverForTests = (start, outcome) =>
        {
            if (window != null || start != prompt.Length) return;
            Assert.Equal(drafts + 1, outcome.VerifiedWindow.Length);
            window = (float[])outcome.VerifiedLogits.Clone();
            accepted = outcome.AcceptedCount;
        };
        List<int> drafted = decoder.GenerateGreedy(prompt, maxNew);
        Assert.True(window != null, $"{fixture} {backend}: no {drafts + 1}-row verify window ran");

        // Row r of the window draws token r + 1 of the stream, as decode step r + 1 does.
        int vocab = model.Config.VocabSize;
        var apart = new double[drafts + 1];
        var floor = new double[drafts + 1];
        string table = "";
        for (int r = 0; r <= drafts; r++)
        {
            float[] row = window.AsSpan(r * vocab, vocab).ToArray();
            int g = r + 1;
            apart[r] = RelL2(row, rows[g]);
            floor[r] = RelL2(managed[g], exactRows[g]);
            table += $"\n  row {r} (token {g}): from the decode row {apart[r]:E2}, floor {floor[r]:E2}; plain {tokens[g]} " +
                $"(margin {RelativeMargin(rows[g]):E2}), the window takes {Argmax(row)}";
        }
        double medianApart = Median(apart), medianFloor = Median(floor);
        string label = $"{fixture} on {backend}: the {drafts + 1}-row window's rows sit {medianApart:E2} (median) from the " +
            $"decode rows, the 8-bit floor {medianFloor:E2}; the window accepted {accepted} of {drafts}{table}";
        output.WriteLine(label);
        Assert.True(medianApart <= 2 * medianFloor, label);

        // The stream is plain decoding's, or parts once where plain's top two are a near tie; and the window accepted every
        // draft before the first such position.
        int d = 0;
        while (d < maxNew && d < drafted.Count && drafted[d] == tokens[d]) d++;
        if (d < maxNew)
        {
            Assert.True(d < drafted.Count, $"{label}\n  the stream ended at {drafted.Count} tokens");
            float[] at = rows[d];
            double gap = (at[tokens[d]] - at[drafted[d]]) / Math.Max(Math.Abs(at[tokens[d]]), 1e-6);
            Assert.True(gap <= tieTolerance, $"{label}\n  the stream parts from plain at token {d}: {drafted[d]} where plain " +
                $"draws {tokens[d]}, {gap:E2} of the top logit below it (a near tie is within {tieTolerance:E1})");
        }
        int clear = 0;
        while (clear < drafts && RelativeMargin(rows[clear + 1]) > tieTolerance) clear++;
        Assert.True(accepted >= clear, $"{label}\n  plain's first {clear} drafted tokens are no near ties");
    }

    /// <summary>Drafts the next tokens of a known stream, up to <paramref name="width"/> a window.</summary>
    private sealed class KnownStream(int[] stream, int width) : ISpeculator
    {
        public string Name => "known-stream";
        public int MaxDraftTokens => width;
        public float MinDraftProb { get; set; }
        public float DefaultMinDraftProb => 0f;
        public bool NeedsHiddenState => false;
        public bool HandlesOwnPrefill => false;

        public int Propose(in DraftContext ctx, List<int> draftOut)
        {
            int p = ctx.Position;
            if (p + 1 >= stream.Length || stream[p] != ctx.LastToken) return 0;
            int count = Math.Min(Math.Min(ctx.MaxTokens, width), stream.Length - p - 1);
            for (int i = 0; i < count; i++) draftOut.Add(stream[p + 1 + i]);
            return count;
        }

        public void Commit(int[] tokens, float[] hRows, int startPos) { }
        public void Reset() { }
        public void Dispose() { }
    }

    private static int Argmax(float[] x)
    {
        int best = 0;
        for (int i = 1; i < x.Length; i++) if (x[i] > x[best]) best = i;
        return best;
    }

    /// <summary>The top logit's lead over the runner-up, relative to the top logit's magnitude.</summary>
    private static double RelativeMargin(float[] x)
    {
        int best = Argmax(x), second = -1;
        for (int v = 0; v < x.Length; v++) if (v != best && (second < 0 || x[v] > x[second])) second = v;
        return (x[best] - x[second]) / Math.Max(Math.Abs(x[best]), 1e-6);
    }

    private static double Median(double[] values)
    {
        double[] sorted = values.OrderBy(v => v).ToArray();
        int n = sorted.Length;
        return n % 2 == 1 ? sorted[n / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
    }

    private static double RelL2(float[] a, float[] b)
    {
        double num = 0, den = 0;
        for (int i = 0; i < a.Length; i++)
        {
            double diff = a[i] - b[i];
            num += diff * diff;
            den += (double)b[i] * b[i];
        }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }
}
