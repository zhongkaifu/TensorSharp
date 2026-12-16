// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Qwen3.5's recurrent commit programs (Qwen35RuntimeModel.RunRecurrentCommitGraph) are found by their first recurrent layer's
// verify buffer alone, and each binds every layer's verify buffers and live states. A finished request's retained slot gives its
// verify buffers back (RecurrentState.ReleaseSpecBuffers) and its programs stayed: the next request whose first verify buffer
// the allocator put where a freed one was ran that request's program, through the freed buffers into the retained slot's states.
// On an A40 (ggml_cuda, Qwen3.5-4B with a DFlash drafter) the server died with "CUDA error: invalid argument" in ggml_cuda_cpy's
// cudaMemcpy2DAsync at the first request after four drafted ones had ended. Verify buffers allocated now drop every commit
// program. The managed CPU executor binds leaves by object identity, which a freed buffer never has again, and ggml binds host
// addresses, which the allocator may hand out again: on either, no program is left when the next request's first window has
// allocated its buffers. ggml_cuda commits through the resident copy (UsesResidentStateCommit), which builds no programs, so the
// test takes the per-layer programs there.
using InferenceWeb.Tests.PrefixCache.Fakes;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;

namespace InferenceWeb.Tests;

public sealed class Qwen35RetainedSlotCommitProgramTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-q35-commit-programs-" + Guid.NewGuid().ToString("N"));
    private readonly int[] _firstPrompt = Enumerable.Range(0, 20).Select(i => 40 + i % 7).ToArray();
    private readonly int[] _secondPrompt = Enumerable.Range(0, 18).Select(i => 3 + (i * 37 + i / 5) % 200).ToArray();

    /// <summary>Tokens the second request generates, and its verify windows' rows (the token before the drafts and two drafts).</summary>
    private const int NewTokens = 16, Width = 3;

    public Qwen35RetainedSlotCommitProgramTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private readonly record struct Greedy(int Token, int RunnerUp, double RelativeMargin);

    private static BackendType BackendOf(string executor) => executor == "managed" ? BackendType.Cpu : TestGates.PinnedGgmlBackend;

    /// <summary>A Qwen3.5 dense fixture as the server runs it (a prefix cache takes finished slots), committing verify windows
    /// through the per-layer programs on every executor.</summary>
    private static Qwen35RuntimeModel Create(string path, BackendType backend)
    {
        using var dtype = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        var model = new Qwen35RuntimeModel(path, backend, 1, null, 1) { ResidentStateCommitDisabledForTests = true };
        model.AttachPrefixCache(new RecordingPayloadSink());
        return model;
    }

    private static int ArgMax(ReadOnlySpan<float> row)
    {
        int best = 0;
        for (int i = 1; i < row.Length; i++)
            if (row[i] > row[best]) best = i;
        return best;
    }

    private static Greedy Top(ReadOnlySpan<float> row)
    {
        int best = ArgMax(row), second = best == 0 ? 1 : 0;
        for (int i = 0; i < row.Length; i++)
            if (i != best && row[i] > row[second]) second = i;
        return new Greedy(best, second, (row[best] - row[second]) / Math.Max(Math.Abs(row[best]), 1e-6));
    }

    private static Qwen35RuntimeModel.DeviceGdnState[] GdnStates(StandardDecoderModel.RecurrentState[][] states)
    {
        Assert.NotNull(states);
        var gdn = states.SelectMany(l => l ?? Array.Empty<StandardDecoderModel.RecurrentState>())
            .OfType<Qwen35RuntimeModel.DeviceGdnState>().ToArray();
        Assert.NotEmpty(gdn);
        return gdn;
    }

    /// <summary>Plain greedy decoding of <paramref name="prompt"/> on <paramref name="id"/>'s slot: <paramref name="count"/>
    /// tokens, each with its runner-up and their relative margin.</summary>
    private static List<Greedy> PlainGreedy(Qwen35RuntimeModel model, string id, int[] prompt, int count)
    {
        var unified = (IUnifiedBatchModel)model;
        var logits = new float[1][];
        Assert.Equal(0, unified.EnsureSequenceSlot(id, 320));
        Assert.True(unified.TryForwardUnified(new[] { id }, new[] { prompt }, new[] { 0 }, logits));
        var plain = new List<Greedy>();
        for (int length = prompt.Length; plain.Count < count; length++)
        {
            plain.Add(Top(logits[0]));
            if (plain.Count < count)
                Assert.True(unified.TryForwardUnified(new[] { id }, new[] { new[] { plain[^1].Token } }, new[] { length }, logits));
        }
        return plain;
    }

    /// <summary>A request that speculates: its prompt, then a window kept in part and one kept whole (each commit runs a
    /// program over its slot's verify buffers).</summary>
    private static void SpeculatingRequest(Qwen35RuntimeModel model, string id, int[] prompt)
    {
        var unified = (IUnifiedBatchModel)model;
        var batched = (IBatchedSpeculativeTarget)model;
        int vocab = model.Config.VocabSize;
        var last = new float[1][];
        Assert.Equal(0, unified.EnsureSequenceSlot(id, 320));
        Assert.True(unified.TryForwardUnified(new[] { id }, new[] { prompt }, new[] { 0 }, last));
        int length = prompt.Length, next = ArgMax(last[0]);
        var logits = new float[Width * vocab];
        foreach (int kept in new[] { 1, Width })
        {
            Assert.True(batched.TryBatchedSpecVerifyLogits(new[] { id }, new[] { length }, Width, Enumerable.Repeat(next, Width).ToArray(), logits, null));
            batched.CommitBatchedSpecVerify(new[] { id }, new[] { length }, new[] { kept });
            next = ArgMax(logits.AsSpan((kept - 1) * vocab, vocab));
            length += kept;
        }
    }

    /// <summary>Greedy speculation of <paramref name="id"/> from <paramref name="prompt"/> through windows of <see cref="Width"/>
    /// rows whose drafts are plain greedy's next tokens, the last draft of every other window wrong (windows kept whole and in
    /// part): the tokens it emits. <paramref name="beforeFirstWindow"/> runs after the prompt, <paramref name="beforeFirstCommit"/>
    /// after the first window's forward.</summary>
    private static List<int> Speculate(Qwen35RuntimeModel model, string id, int[] prompt, IReadOnlyList<Greedy> plain,
        Action beforeFirstWindow, Action beforeFirstCommit)
    {
        var unified = (IUnifiedBatchModel)model;
        var batched = (IBatchedSpeculativeTarget)model;
        int vocab = model.Config.VocabSize;
        var last = new float[1][];
        Assert.Equal(0, unified.EnsureSequenceSlot(id, 320));
        Assert.True(unified.TryForwardUnified(new[] { id }, new[] { prompt }, new[] { 0 }, last));
        var stream = new List<int> { ArgMax(last[0]) };
        int length = prompt.Length;
        var logits = new float[Width * vocab];
        beforeFirstWindow();
        for (int w = 0; stream.Count < NewTokens; w++)
        {
            var tokens = new int[Width];
            tokens[0] = stream[^1];
            for (int d = 1; d < Width; d++) tokens[d] = plain[Math.Min(stream.Count + d - 1, plain.Count - 1)].Token;
            if (w % 2 == 1) tokens[Width - 1] = (tokens[Width - 1] + 1) % vocab;
            Assert.True(batched.TryBatchedSpecVerifyLogits(new[] { id }, new[] { length }, Width, tokens, logits, null));
            if (w == 0) beforeFirstCommit();
            int kept = 1;
            while (kept < Width && ArgMax(logits.AsSpan((kept - 1) * vocab, vocab)) == tokens[kept])
                stream.Add(tokens[kept++]);
            stream.Add(ArgMax(logits.AsSpan((kept - 1) * vocab, vocab)));
            batched.CommitBatchedSpecVerify(new[] { id }, new[] { length }, new[] { kept });
            length += kept;
        }
        return stream;
    }

    /// <summary>
    /// A request speculates and ends: its retained slot gives every verify buffer back, and its commit programs stay through the
    /// next request's prompt. That request's first verify window allocates its own buffers, and none of those programs is left
    /// before its first commit; its commits build their own, and its stream is plain greedy decoding's (on ggml up to a near-tie,
    /// where its verify rows round apart from the one-row steps).
    /// </summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void ANewRequestsVerifyBuffersDropTheRetainedSlotsCommitPrograms(string executor)
    {
        BackendType backend = BackendOf(executor);
        string path = new Qwen35DenseSyntheticModelBuilder { Layers = 8, UntiedOutput = true }.Write(Path.Combine(_dir, "q35-dense.gguf"));
        List<Greedy> plain;
        using (Qwen35RuntimeModel reference = Create(path, backend))
            plain = PlainGreedy(reference, "b", _secondPrompt, NewTokens + Width);

        using Qwen35RuntimeModel model = Create(path, backend);
        SpeculatingRequest(model, "a", _firstPrompt);
        int programs = model.CommitGraphsForTests;
        Assert.True(programs > 0, $"{backend}: the first request's commits ran no per-layer commit program");

        Assert.True(model.RetainSequenceCacheAs("a", "a:turn1"));
        Assert.All(GdnStates(model.RetainedStatesForTests("a:turn1")), s =>
        {
            Assert.Equal(0, s.SnapshotCapacity);
            Assert.Null(s.Verify);
            Assert.Null(s.ConvHistory);
        });
        Assert.Equal(programs, model.CommitGraphsForTests);

        List<int> stream = Speculate(model, "b", _secondPrompt, plain,
            beforeFirstWindow: () => Assert.Equal(programs, model.CommitGraphsForTests),
            beforeFirstCommit: () =>
            {
                Assert.All(GdnStates(model.SlotStatesForTests("b")), s => Assert.True(s.SnapshotCapacity >= Width));
                Assert.True(model.CommitGraphsForTests == 0,
                    $"{backend}: {model.CommitGraphsForTests} commit programs over the finished request's freed verify buffers " +
                    "outlived the next request's first verify buffers");
            });
        Assert.True(model.CommitGraphsForTests > 0, $"{backend}: the next request's commits ran no per-layer commit program");

        double nearTie = backend == BackendType.Cpu ? 0 : 1e-2;
        for (int i = 0; i < NewTokens; i++)
        {
            if (stream[i] == plain[i].Token) continue;
            Assert.True(nearTie > 0 && plain[i].RelativeMargin <= nearTie && stream[i] == plain[i].RunnerUp,
                $"{backend}: token {i} is {stream[i]}, plain greedy {plain[i].Token} (runner-up {plain[i].RunnerUp}, " +
                $"relative margin {plain[i].RelativeMargin:E2})");
            break;
        }
    }
}
