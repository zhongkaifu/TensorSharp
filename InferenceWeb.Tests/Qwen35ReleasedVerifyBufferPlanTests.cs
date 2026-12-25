// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Qwen3.5's Gated DeltaNet states hold verify buffers (Qwen35RuntimeModel.DeviceGdnState: each row's recurrence output and
// state, the conv history) that a slot gives back when the prefix cache retains it or the device room reclaims them
// (RecurrentState.ReleaseSpecBuffers). The verify windows traced over them stay in the graph cache. ggml binds a leaf by its
// host address and keeps a device copy of it by that address: freed, the copy goes. A state's first buffers after a release
// were taken for a state's first buffers ever, which drop no plan, and the allocator gives back the address a freed buffer of
// the same size had, so the slot's next verify window had its cached plan's signature and ran over the freed device copies.
// On an A40, Qwen4-35B-A3B (a Qwen3.5-family trunk) failed with "CUDA error: invalid argument" in ggml_cuda_cpy's
// cudaMemcpyAsync, or an illegal memory access, at the second speculative request with DFlash2 at three drafts, and at later
// ones with its MTP head. Buffers allocated after a release now drop the plans, as buffers that move always did.
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;

namespace InferenceWeb.Tests;

public sealed class Qwen35ReleasedVerifyBufferPlanTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-q35-released-verify-" + Guid.NewGuid().ToString("N"));

    /// <summary>Verify windows of this many rows, each kept whole but the last of every other one.</summary>
    private const int Width = 4, Windows = 6, ReleaseAfter = 2;

    public Qwen35ReleasedVerifyBufferPlanTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private static Qwen35RuntimeModel.DeviceGdnState[] GdnStates(StandardDecoderModel.RecurrentState[][] states)
    {
        Assert.NotNull(states);
        var gdn = states.SelectMany(l => l ?? Array.Empty<StandardDecoderModel.RecurrentState>())
            .OfType<Qwen35RuntimeModel.DeviceGdnState>().ToArray();
        Assert.NotEmpty(gdn);
        return gdn;
    }

    /// <summary>One request's verify windows over fixed tokens: every window's logits. With <paramref name="release"/>, after
    /// <see cref="ReleaseAfter"/> windows the slot gives its verify buffers back, as the device room's reclaim does, and its
    /// next windows allocate them again.</summary>
    private static List<float[]> Windowed(Qwen35RuntimeModel model, int[] text, int prompt, bool release, List<string> stale = null)
    {
        var unified = (IUnifiedBatchModel)model;
        var batched = (IBatchedSpeculativeTarget)model;
        int vocab = model.Config.VocabSize;
        var last = new float[1][];
        Assert.Equal(0, unified.EnsureSequenceSlot("r", prompt + Windows * Width + 16));
        Assert.True(unified.TryForwardUnified(new[] { "r" }, new[] { text[..prompt] }, new[] { 0 }, last));
        var windows = new List<float[]>();
        int length = prompt, madeAtRelease = -1;
        int Made() => model.GraphBuilds + model.GraphMoves;
        using (batched.BeginBatchedSpeculation())
            for (int w = 0; w < Windows; w++)
            {
                if (release && w == ReleaseAfter)
                    foreach (Qwen35RuntimeModel.DeviceGdnState state in GdnStates(model.SlotStatesForTests("r")))
                    {
                        Assert.True(state.SnapshotCapacity > 0, "the window before the release allocated no verify buffers");
                        state.ReleaseSpecBuffers(keepInPlaceBuffers: false);
                    }
                if (release && w == ReleaseAfter)
                {
                    Assert.True(model.BoundGraphCountForTests > 0, "no plan of the windows before the release is cached");
                    madeAtRelease = Made();
                }
                var logits = new float[Width * vocab];
                Assert.True(batched.TryBatchedSpecVerifyLogits(new[] { "r" }, new[] { length }, Width, text[length..(length + Width)], logits, null),
                    $"window {w} at {length}");
                windows.Add(logits);
                // Every plan that binds states after the first window past the release was built or bound after it: none that binds
                // the freed buffers is left for a window whose new buffers got their addresses.
                if (release && w == ReleaseAfter && stale != null && model.BoundGraphCountForTests > Made() - madeAtRelease)
                    stale.Add($"{model.BoundGraphCountForTests} plans bind states, {Made() - madeAtRelease} built or bound since the release");
                int kept = w % 2 == 1 ? Width - 1 : Width;
                batched.CommitBatchedSpecVerify(new[] { "r" }, new[] { length }, new[] { kept });
                length += kept;
            }
        model.OnSequenceReleased("r");
        return windows;
    }

    /// <summary>
    /// A slot's verify windows, its verify buffers given back after two of them, then four more windows that allocate them
    /// again: once they have, the graph cache holds no plan traced over the freed buffers (one whose new buffers the allocator
    /// put at the old addresses would run over the freed device copies), and every window's logits are the same request's
    /// without the release, bit for bit.
    /// </summary>
    [Fact]
    public void WindowsAfterTheVerifyBuffersWereGivenBackRunOverTheNewOnes()
    {
        BackendType backend = TestGates.PinnedGgmlBackend;
        string path = new Qwen35DenseSyntheticModelBuilder { Layers = 8, UntiedOutput = true }.Write(Path.Combine(_dir, "q35-dense.gguf"));
        int[] text = Enumerable.Range(0, 64 + Windows * Width + 4).Select(i => 3 + (i * 37 + i / 5) % 200).ToArray();
        List<float[]> reference;
        using (KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32))
        {
            using (var model = new Qwen35RuntimeModel(path, backend))
                reference = Windowed(model, text, 64, release: false);
            using var released = new Qwen35RuntimeModel(path, backend);
            var stale = new List<string>();
            List<float[]> windows = Windowed(released, text, 64, release: true, stale);
            Assert.True(stale.Count == 0, $"{backend}: plans traced over the freed verify buffers outlived them: {string.Join("; ", stale)}");
            for (int w = 0; w < Windows; w++)
                Assert.True(windows[w].AsSpan().SequenceEqual(reference[w]),
                    $"{backend}: window {w} ({(w < ReleaseAfter ? "before" : "after")} the release) is not the request's window without it");
        }
    }
}
