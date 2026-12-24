// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Device room for a request's pictures (StandardDecoderModel.MediaRoom.cs): an encoder the device has no memory for gets it from what
// no running request uses, the oldest conversations' copies last and never the ones of the conversation the picture's request
// continues; beside a running request that holds the memory it waits for that one to finish; and a picture that would not fit
// beside no other request is refused with the numbers - and the same for the prompt step that runs an encoded picture's rows, and
// for the encoder's weights, which go to the device with the first picture after the load. The device's readings, the encoder's and
// the step's failures are stand-ins, the conversations, their copies and the encodes are real. Gemma 4 26B-A4B on a 24 GB card
// answered 38 of 38 picture requests sent eight at a time with a bare HTTP 500, the card full of finished conversations.
using ImageMagick;
using Microsoft.Extensions.Logging.Abstractions;

using InferenceWeb.Tests.PrefixCache.Fakes;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Models;
using TensorSharp.Models.Graph;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Scheduling.PrefixCache;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

public sealed class MediaRoomTests : IDisposable
{
    private const long MB = 1L << 20, GB = 1L << 30;

    /// <summary>The errors of an encoder's graph on ggml_cuda: a card too full to start a run, and an allocation the device refused.</summary>
    private const string TooFull = "graph builder: failed to allocate the graph's compute memory (the CUDA device has 46.6 MB free, under the 128 MB a run keeps for ggml-cuda)";

    private static string Refused(int mib)
        => $"graph builder: failed to allocate the graph's compute memory. (ggml_backend_cuda_buffer_type_alloc_buffer: allocating {mib}.00 MiB on device 0: cudaMalloc failed)";

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-media-room-" + Guid.NewGuid().ToString("N"));
    private readonly long? _hostMemory = StandardDecoderModel.HostMemoryAvailableForTests.Value;

    private readonly ITestOutputHelper _output;

    public MediaRoomTests(ITestOutputHelper output)
    {
        _output = output;
        Directory.CreateDirectory(_dir);
        StandardDecoderModel.HostMemoryAvailableForTests.Value = 1L << 50;   // the host has room for any conversation's rows
    }

    public void Dispose()
    {
        StandardDecoderModel.HostMemoryAvailableForTests.Value = _hostMemory;
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    /// <summary>A text model with its vision tower behind an engine, and the conversations it served.</summary>
    private sealed class Host : IDisposable
    {
        private readonly MediaRoomTests _test;
        private readonly Dictionary<string, List<int>> _seen = new();

        /// <param name="coldTower">The tower's warm-up is left to the host, as a server leaves it: its weights go to the device with
        /// the first picture (a family without a warm-up, Gemma 4 for one, places them so everywhere).</param>
        public Host(MediaRoomTests test, BackendType backend, bool coldTower = false, SyntheticGguf.GgmlType weights = SyntheticGguf.GgmlType.BF16)
        {
            _test = test;
            using var dtype = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
            string text = Path.Combine(test._dir, $"q35-pictures-{weights}.gguf"), tower = Path.Combine(test._dir, "tower.gguf");
            if (!File.Exists(text)) new Qwen35DenseSyntheticModelBuilder { Layers = 8, UntiedOutput = true, ImageTokens = true, WeightType = weights }.Write(text);
            if (!File.Exists(tower))
                QwenVLSyntheticMmprojBuilder.Write(tower, new QwenVLSyntheticMmprojBuilder.Spec
                {
                    ImageSize = 64, Hidden = 64, Intermediate = 96, Heads = 4, Blocks = 2, ProjectionDim = Qwen35DenseSyntheticModelBuilder.Hidden,
                });
            Model = new Qwen35RuntimeModel(text, backend, 1, null, 1);
            Model.DeviceMemoryProbe = () => (64 * GB, 64 * GB);
            Model.DefersMediaWarmUps = coldTower;
            Model.LoadVisionEncoder(tower);
            Engine = new InferenceEngine(Model, new SchedulerConfig
            {
                MaxNumBatchedTokens = 512, MaxNumRunningSequences = 4, NumBlocks = 512, BlockSize = 16, EnablePrefixCaching = true,
                StopRepetition = false,
            }, NullLogger.Instance);
        }

        public Qwen35RuntimeModel Model { get; }
        public InferenceEngine Engine { get; }

        /// <summary>The kept states with copies on the device. Read under the compute lock: beside a step the store changes.</summary>
        public int OnDevice => Model.RetainedPayloadKeys.Count(k => Model.RetainedDeviceBytesForTests(k) > 0);

        /// <summary>The device bytes the tower's weights take.</summary>
        public long TowerBytes
        {
            get
            {
                NetworkWeights weights = Model.VisionEncoder.Graph.Weights;
                return weights.Names.Select(weights.Get).Select(w => w.Quantized?.Data ?? TensorComputePrimitives.GetStoragePointer(w.Dense)).Distinct()
                    .Sum(data => Math.Max(0, GgmlBasicOps.CachedBufferBytes(data)));
            }
        }

        /// <summary>What the encoder's next runs fail with (null: they run).</summary>
        public Func<string?>? EncoderFails { set => Model.VisionEncoder.Graph.RunFailureForTests = value!; }

        /// <summary>Every step takes a few milliseconds longer, so that a running reply outlasts what the test does beside it on any
        /// device (1,500 steps of this model end within half a second on a fast one).</summary>
        public bool SlowSteps
        {
            set => Model.ForwardAllocationFailureForTests = !value ? null : (_, _) =>
            {
                Thread.Sleep(2);
                return false;
            };
        }

        /// <summary>A kept state's copies are 4 GB of the stand-in device, so what the device lacks is theirs to give.</summary>
        public void LargeConversations() => Model.RetainedPayloadBytesForTests = key => Model.RetainedDeviceBytesForTests(key) > 0 ? 4 * GB : 0;

        private List<int> Next(string scope, IEnumerable<int> turn) => _seen.GetValueOrDefault(scope, new()).Concat(turn).ToList();

        /// <summary>A text turn of <paramref name="scope"/>'s conversation: its tokens, and how many came from the cache.</summary>
        public async Task<(List<int> Reply, int Reused, int Before)> Turn(string scope, int tokens, int seed)
        {
            var random = new Random(seed);
            int before = Next(scope, Array.Empty<int>()).Count;
            List<int> prompt = Next(scope, Enumerable.Range(0, tokens).Select(_ => 41 + random.Next(90)));
            var request = new SequenceState($"{scope}-{prompt.Count}", prompt, 4, 16, SamplingConfig.Greedy, cacheScope: scope);
            await Finish(request);
            _seen[scope] = prompt.Concat(request.OutputTokens).ToList();
            return (request.OutputTokens.ToList(), request.PrefixCacheReusedTokens, before);
        }

        public async Task Finish(SequenceState request)
        {
            await Engine.SubmitRequest(request).Completion.WaitAsync(TimeSpan.FromMinutes(2));
            await Engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromMinutes(1));
        }

        /// <summary>The media half of a turn with a picture after <paramref name="text"/> tokens in <paramref name="scope"/>'s
        /// conversation, as the server runs it: on the request's thread, with the compute lock held.</summary>
        public Prepared Prepare(string scope, string id, CancellationToken cancel = default, int text = 9, int picture = 7, params int[] after)
        {
            var history = new List<ChatMessage> { new() { Role = "user", Content = "Describe.", ImagePaths = new() { _test.Picture(picture) } } };
            List<int> prompt = Next(scope, Enumerable.Range(0, text).Select(i => 60 + i % 9).Append(Qwen35DenseSyntheticModelBuilder.VisionStart)
                .Append(Qwen35DenseSyntheticModelBuilder.ImagePad).Append(Qwen35DenseSyntheticModelBuilder.VisionEnd).Concat(Enumerable.Range(70, 11)).Concat(after));
            GpuLockWaiters.Enter(Model.GpuComputeLock);
            lock (Model.GpuComputeLock)
            {
                GpuLockWaiters.Exit(Model.GpuComputeLock);
                try
                {
                    List<int> expanded = Model.MultimodalInjector.ProcessPromptTokens(history, prompt, id, scope, cancel);
                    return new Prepared(id, scope, expanded, Model.MultimodalInjector.GetPreparedMediaSpans(id));
                }
                catch
                {
                    Model.MultimodalInjector.ClearPreparedPromptState(id);
                    throw;
                }
            }
        }

        /// <summary>The reply to a prepared turn, and how many of its tokens came from the cache.</summary>
        public async Task<(List<int> Reply, int Reused)> Answer(Prepared turn)
        {
            try
            {
                Assert.True(Assert.Single(turn.Spans).End - turn.Spans[0].Start > 1, "the picture was not expanded");
                var request = new SequenceState(turn.Id, turn.Tokens, 6, 16, SamplingConfig.Greedy, mediaSpans: turn.Spans, cacheScope: turn.Scope);
                await Finish(request);
                return (request.OutputTokens.ToList(), request.PrefixCacheReusedTokens);
            }
            finally
            {
                Model.MultimodalInjector.ClearPreparedPromptState(turn.Id);
            }
        }

        public void Dispose()
        {
            Engine.Dispose();
            Model.Dispose();
        }
    }

    private sealed record Prepared(string Id, string Scope, List<int> Tokens, IReadOnlyList<PromptMediaSpan> Spans);

    private string Picture(int seed)
    {
        string path = Path.Combine(_dir, $"picture-{seed}.png");
        if (File.Exists(path)) return path;
        const uint width = 160, height = 96;
        var rgb = new byte[width * height * 3];
        new Random(seed).NextBytes(rgb);
        using var image = new MagickImage(rgb, new PixelReadSettings(width, height, StorageType.Char, "RGB"));
        image.Write(path, MagickFormat.Png);
        return path;
    }

    /// <summary>A request that runs beside the picture for <paramref name="reply"/> steps.</summary>
    private static SequenceState Running(int reply, string id = "run")
    {
        SamplingConfig untilTheLimit = SamplingConfig.Greedy;
        untilTheLimit.IgnoreEos = true;
        return new(id, Enumerable.Range(50, 40).ToList(), reply, 16, untilTheLimit, cacheScope: id);
    }

    /// <summary>What the picture's turn answers on a device with room, after <paramref name="before"/> in its conversation.</summary>
    private async Task<List<int>> Reference(BackendType backend, Func<Host, Task>? before = null, string scope = "picture", int text = 9)
    {
        using var host = new Host(this, backend);
        if (before != null) await before(host);
        return (await host.Answer(host.Prepare(scope, "reference", text: text))).Reply;
    }

    // ---------------------------------------------------------------- alone

    [GgmlFact(BackendType.GgmlCuda)]
    public Task APictureAloneTakesTheOldestConversationsRoomBeforeItsRunOnCuda() => AssertRoomMade(BackendType.GgmlCuda, 46 * MB, TooFull);

    [GgmlFact(BackendType.GgmlCuda)]
    public Task APictureAloneTakesTheRoomItsRunWasRefusedOnCuda() => AssertRoomMade(BackendType.GgmlCuda, 600 * MB, Refused(1200));

    // (ggml_vulkan keeps 1 GB of this device free beside the slots, twice what ggml_cuda does: with 600 MB free the room is made first there.)
    [GgmlFact(BackendType.GgmlVulkan)]
    public Task APictureAloneTakesTheOldestConversationsRoomBeforeItsRunOnVulkan() => AssertRoomMade(BackendType.GgmlVulkan, 600 * MB, Refused(1200));

    [GgmlFact(BackendType.GgmlVulkan)]
    public Task APictureAloneTakesTheRoomItsRunWasRefusedOnVulkan() => AssertRoomMade(BackendType.GgmlVulkan, 1100 * MB, Refused(1400));

    /// <summary>The device is full of three finished conversations and no request runs: the picture is encoded once the copies of the
    /// oldest went to the host, as many as it needs - before its encoder ran where the device has less free than is kept free
    /// beside the slots, else on the encoder's refusal - and answered as on a device with room; every conversation resumes afterwards.</summary>
    private async Task AssertRoomMade(BackendType backend, long free, string failure)
    {
        List<int> expected = await Reference(backend);
        using var host = new Host(this, backend);
        for (int i = 0; i < 3; i++) await host.Turn("abc"[i].ToString(), 40, i);
        int kept = host.OnDevice, failures = 0;
        Assert.True(kept >= 3, $"{kept} states on the device");

        host.LargeConversations();
        bool full = true;
        host.Model.DeviceMemoryProbe = () => (full && host.OnDevice > kept - 2 ? free : 8 * GB, 16 * GB);
        host.EncoderFails = () =>
        {
            if (host.OnDevice <= kept - 2) return null;
            failures++;
            return failure;
        };
        Prepared turn = host.Prepare("picture", "p");
        long keptFree = backend == BackendType.GgmlCuda ? 512 * MB : GB;   // StandardDecoderModel.SlotHeadroom of 16 GB
        Assert.Equal(free < keptFree ? 0 : 1, failures);
        Assert.Equal((2, 0, 0), (host.Model.IdleRoomStages[4], host.Model.IdleRoomStages[5], host.Model.MediaWaits));
        full = false;
        Assert.Equal(expected, (await host.Answer(turn)).Reply);
        foreach (string scope in new[] { "a", "b", "c" })
        {
            var (_, reused, before) = await host.Turn(scope, 5, 9);
            Assert.True(reused >= before - 1, $"{scope} resumed at {reused} of {before}");
        }
        Assert.Empty(PrefixTreeInvariantChecker.CheckOnce(host.Engine.RadixCache!.Tree));
    }

    /// <summary>Within a memory limit that has no room for the conversations' rows they are released, but not the oldest one here: it is
    /// the one the picture's request continues, and its turn resumes from it.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public async Task TheConversationAPictureContinuesIsNotReleasedForIt()
    {
        List<int> expected = await Reference(BackendType.GgmlCuda, async h => await h.Turn("a", 40, 0), "a");
        using var host = new Host(this, BackendType.GgmlCuda);
        for (int i = 0; i < 3; i++) await host.Turn("abc"[i].ToString(), 40, i);
        int own = host.Model.RetainedPayloadKeys.Count(k => host.Engine.RadixCache!.IsStateOf(k, "a"));
        Assert.True(own >= 1 && own < host.OnDevice, $"{own} of {host.OnDevice} states are the conversation's");
        StandardDecoderModel.HostMemoryAvailableForTests.Value = 64 * MB;

        host.LargeConversations();
        bool full = true;
        host.Model.DeviceMemoryProbe = () => (full && host.OnDevice > own ? 600 * MB : 8 * GB, 16 * GB);
        host.EncoderFails = () => full && host.OnDevice > own ? Refused(1200) : null;
        Prepared turn = host.Prepare("a", "p");
        Assert.True(host.Model.IdleRoomStages[5] >= 2);
        Assert.All(host.Model.RetainedPayloadKeys, k => Assert.True(host.Engine.RadixCache!.IsStateOf(k, "a")));
        full = false;
        (List<int> reply, int reused) = await host.Answer(turn);

        Assert.True(reused >= 40, $"the picture's turn resumed at {reused}");
        Assert.Equal(expected, reply);
        Assert.Equal(0, (await host.Turn("b", 5, 9)).Reused);
        Assert.Empty(PrefixTreeInvariantChecker.CheckOnce(host.Engine.RadixCache!.Tree));
    }

    // ---------------------------------------------------------------- beside a running request

    /// <summary>A running request holds the memory: the picture waits for it to finish instead of failing, the running reply is the one
    /// it gives alone, a slot admitted meanwhile would leave the picture its room, and the picture is answered as on a device with
    /// room. A client that goes away ends the wait at once.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public async Task APictureWaitsForTheRunningRequestThatHoldsTheMemory()
    {
        const int Reply = 1500;
        List<int> expected = await Reference(BackendType.GgmlCuda), alone;
        using (var roomy = new Host(this, BackendType.GgmlCuda))
        {
            SequenceState reference = Running(Reply);
            await roomy.Finish(reference);
            alone = reference.OutputTokens.ToList();
        }

        using var host = new Host(this, BackendType.GgmlCuda);
        await host.Turn("a", 40, 0);
        host.Model.DeviceMemoryProbe = () => (2 * GB, 16 * GB);
        host.EncoderFails = () => host.Model.RunningSlotCountForTests > 0 ? Refused(3000) : null;
        long Deficit() { lock (host.Model.GpuComputeLock) return host.Model.DeviceSlotDeficitBytes; }
        async Task Waits(int count)
        {
            for (int i = 0; host.Model.MediaWaits < count; i++)
            {
                Assert.True(i < 6000, "the picture does not wait");
                await Task.Delay(5);
            }
        }

        SequenceState run = Running(Reply);
        host.SlowSteps = true;
        InferenceRequestHandle running = host.Engine.SubmitRequest(run);
        await foreach (int _ in running.Tokens.ReadAllAsync()) break;
        Assert.Equal(0, Deficit());

        using var gone = new CancellationTokenSource();
        Task<Prepared> left = Task.Run(() => host.Prepare("picture", "gone", gone.Token));
        await Waits(1);
        gone.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => left).WaitAsync(TimeSpan.FromMinutes(1));
        Assert.Equal(0, Deficit());

        Task<Prepared> picture = Task.Run(() => host.Prepare("picture", "p"));
        await Waits(2);
        Assert.True(Deficit() > 0, "a slot admitted now would take the room the picture waits for");
        Assert.False(running.Completion.IsCompleted, "the running request ended before the picture waited for it");
        host.SlowSteps = false;
        await running.Completion.WaitAsync(TimeSpan.FromMinutes(2));

        Prepared turn = await picture.WaitAsync(TimeSpan.FromMinutes(1));
        Assert.Equal(0, Deficit());
        Assert.Equal(Reply, alone.Count);
        Assert.Equal(alone, run.OutputTokens);
        Assert.Equal(expected, (await host.Answer(turn)).Reply);
        Assert.Equal((2, 0), (host.Model.MediaWaits, host.Model.IdleRoomStages[5]));
    }

    // ---------------------------------------------------------------- the encoder's weights

    /// <summary>The tower's weights go to the device with the first picture after the load, and their room is made before any of them
    /// goes: from a finished conversation; beside a running request that leaves too little the picture waits with none placed, and
    /// the running reply is the one it gives alone (placed at once, they took its next step's memory and the reply ended there);
    /// alone on a device they do not fit, one byte short, the refusal names them. A picture that finds them there asks for none.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public async Task TheFirstPictureMakesItsTowersWeightsRoomBeforeTheyArePlaced()
    {
        const int Reply = 1500;
        const long Headroom = 512 * MB;   // what a slot leaves free of a 16 GB ggml_cuda device
        List<int> expected, alone;
        long weights;
        using (var roomy = new Host(this, BackendType.GgmlCuda, coldTower: true))
        {
            Assert.Equal(0, roomy.TowerBytes);
            expected = (await roomy.Answer(roomy.Prepare("picture", "reference"))).Reply;
            weights = roomy.TowerBytes;
            Assert.True(weights > 0, "no weight of the tower went to the device");
            SequenceState reference = Running(Reply);
            await roomy.Finish(reference);
            alone = reference.OutputTokens.ToList();
        }

        using (var host = new Host(this, BackendType.GgmlCuda, coldTower: true))
        {
            await host.Turn("a", 40, 0);
            int kept = host.OnDevice;
            host.LargeConversations();
            host.Model.DeviceMemoryProbe = () => (host.OnDevice == kept ? Headroom + weights - 1 : 8 * GB, 16 * GB);
            Prepared first = host.Prepare("picture", "first");
            Assert.Equal((1, 0, 0), (host.Model.IdleRoomStages[4], host.Model.IdleRoomStages[5], host.Model.MediaWaits));
            Assert.Equal(weights, host.TowerBytes);
            host.Model.DeviceMemoryProbe = () => (Headroom, 16 * GB);
            host.Prepare("other", "second", picture: 8);
            Assert.Equal(1, host.Model.IdleRoomStages[4]);
            host.Model.DeviceMemoryProbe = () => (64 * GB, 64 * GB);
            Assert.Equal(expected, (await host.Answer(first)).Reply);
        }

        using (var host = new Host(this, BackendType.GgmlCuda, coldTower: true))
        {
            SequenceState run = Running(Reply);
            host.SlowSteps = true;
            InferenceRequestHandle running = host.Engine.SubmitRequest(run);
            await foreach (int _ in running.Tokens.ReadAllAsync()) break;
            int media = -1;   // the running request finds the room its own slot asks for
            host.Model.DeviceMemoryProbe = () => (Environment.CurrentManagedThreadId == media && host.Model.RunningSlotCountForTests > 0
                ? Headroom + weights - 1 : 8 * GB, 16 * GB);
            Task<Prepared> picture = Task.Run(() =>
            {
                media = Environment.CurrentManagedThreadId;
                return host.Prepare("picture", "beside");
            });
            for (int i = 0; host.Model.MediaWaits == 0; i++)
            {
                Assert.True(i < 6000 && !picture.IsCompleted, "the picture does not wait");
                await Task.Delay(5);
            }
            Assert.Equal(0, host.TowerBytes);
            Assert.False(running.Completion.IsCompleted, "the running request ended before the picture waited for it");
            host.SlowSteps = false;
            await running.Completion.WaitAsync(TimeSpan.FromMinutes(2));
            Assert.Equal(alone, run.OutputTokens);
            Assert.Equal(expected, (await host.Answer(await picture.WaitAsync(TimeSpan.FromMinutes(1)))).Reply);
            Assert.Equal((1, weights), (host.Model.MediaWaits, host.TowerBytes));
        }

        using (var host = new Host(this, BackendType.GgmlCuda, coldTower: true))
        {
            long free = 128 * MB + weights - 1;
            host.Model.DeviceMemoryProbe = () => (free, 16 * GB);
            var refused = Assert.Throws<DeviceMemoryExhaustedException>(() => host.Prepare("picture", "refused"));
            Assert.Equal((free + 1, free), (refused.NeededBytes, refused.FreeBytes));
            Assert.Contains("are the encoder's weights", refused.Message);
            Assert.Equal(0, host.TowerBytes);
            free++;
            Prepared turn = host.Prepare("picture", "fits");
            host.Model.DeviceMemoryProbe = () => (64 * GB, 64 * GB);
            Assert.Equal(expected, (await host.Answer(turn)).Reply);
        }
    }

    [GgmlFact(BackendType.GgmlCuda)]
    public Task APictureAfterAWarmUpWithoutMemoryIsAnsweredOnCuda() => AssertAnsweredAfterAWarmUpWithoutMemory(BackendType.GgmlCuda);

    [GgmlFact(BackendType.GgmlMetal)]
    public Task APictureAfterAWarmUpWithoutMemoryIsAnsweredOnMetal() => AssertAnsweredAfterAWarmUpWithoutMemory(BackendType.GgmlMetal);

    /// <summary>The tower's warm-up finds no memory once the server is up: the first picture sets the tower up and is answered as where the
    /// warm-up ran.</summary>
    private async Task AssertAnsweredAfterAWarmUpWithoutMemory(BackendType backend)
    {
        List<int> expected = await Reference(backend);
        using var host = new Host(this, backend, coldTower: true);
        host.EncoderFails = () => "failed to allocate the graph's compute memory (fixture)";
        lock (host.Model.GpuComputeLock)
            Assert.Contains("failed to allocate", Assert.Throws<InvalidOperationException>(() => host.Model.RunMediaWarmUps()).Message);
        host.EncoderFails = null;
        Assert.Equal(expected, (await host.Answer(host.Prepare("picture", "first"))).Reply);
    }

    // ---------------------------------------------------------------- the prompt step of an encoded picture

    /// <summary>A picture's rows that found no memory leave their slot as it was, the M-RoPE delta they would have given it included: the
    /// text that runs in their place gives the logits it gives where no picture was tried.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void APicturesRefusedStepLeavesTheSlotsPositionsAsTheyWere()
    {
        using var host = new Host(this, BackendType.GgmlCuda);
        Prepared turn = host.Prepare("picture", "p");
        (int start, int end) = (turn.Spans[0].Start, turn.Spans[0].End);
        int[] Tokens(int from, int to) => turn.Tokens.GetRange(from, to - from).ToArray();
        float[] After(string id, bool refused)
        {
            host.Model.EnsureSequenceSlot(id, 256);
            host.Model.ForwardUnifiedMedia(id, Tokens(0, start), 0);
            if (refused)
            {
                Assert.True(host.Model.MultimodalInjector.QueuePromptEmbeddingsForSlice(start, end - start, "p"));
                host.Model.ForwardAllocationFailureForTests = (_, _) => true;
                var ex = Assert.Throws<DeviceMemoryExhaustedException>(() => host.Model.ForwardUnifiedMedia(id, Tokens(start, end), start));
                Assert.Equal(0, ex.RowsRun![id]);
                host.Model.ForwardAllocationFailureForTests = null;
            }
            return host.Model.ForwardUnifiedMedia(id, Tokens(end, turn.Tokens.Count), start);
        }
        lock (host.Model.GpuComputeLock) Assert.Equal(After("text", refused: false), After("p", refused: true));
    }


    /// <summary>A step of a picture's prompt that goes on into the tokens of its reply (a request that gave its slot back computes them
    /// together) gives the logits of the same tokens as one longer prompt, and so does the token after it, bit for bit.</summary>
    [Theory]
    [InlineData(0)]    // the prompt and the reply in one step
    [InlineData(5)]    // from the text before the picture
    [InlineData(20)]   // from within its rows
    public void APicturesReplyComputedAgainGivesTheLogitsOfALongerPrompt(int from)
    {
        using var host = new Host(this, TestGates.PinnedGgmlBackend);
        int[] said = { 91, 64, 90, 55, 43 };
        Prepared reply = host.Prepare("picture", "reply"), prompt = host.Prepare("picture", "prompt", after: said);
        Assert.Equal(reply.Tokens.Concat(said), prompt.Tokens);
        Assert.InRange(from, 0, reply.Spans[0].End - 1);
        float[][] Logits(string id)
        {
            host.Model.EnsureSequenceSlot(id, 256);
            float[] last = Array.Empty<float>();
            foreach ((int start, int end) in new[] { (0, from), (from, prompt.Tokens.Count) })
            {
                if (start == end) continue;
                Assert.True(host.Model.MultimodalInjector.QueuePromptEmbeddingsForSlice(start, end - start, id));
                last = (float[])host.Model.ForwardUnifiedMedia(id, prompt.Tokens.GetRange(start, end - start).ToArray(), start).Clone();
            }
            var next = new float[1][];
            Assert.True(host.Model.TryForwardUnified(new[] { id }, new[] { new[] { 77 } }, new[] { prompt.Tokens.Count }, next));
            return new[] { last, (float[])next[0].Clone() };
        }
        lock (host.Model.GpuComputeLock) Assert.Equal(Logits("prompt"), Logits("reply"));
    }

    /// <summary>A reply to a picture runs beside others and no step of them finds memory: the picture's request, the youngest, gives its slot
    /// back and computes its prompt and what it said again once another has finished. Finds that no memory either, beside a reply that
    /// still runs, it waits for that one too. Each token of it is drawn from the logits it is drawn from where there is memory, but for
    /// what a row takes from the rows it is computed with: from their K/V in F16, and on Metal from ggml's product for many rows.</summary>
    [Theory]
    [InlineData(4, 1)]
    [InlineData(7, 1)]
    [InlineData(4, 2)]
    public async Task APicturesReplyThatGaveItsSlotBackGoesOnAsItWas(int after, int times)
    {
        const int Reply = 12;
        async Task<(float[][] Logits, int Preemptions)> Serve(bool full)
        {
            using var host = new Host(this, TestGates.PinnedGgmlBackend, weights: SyntheticGguf.GgmlType.F32);
            SequenceState[] others = Enumerable.Range(1, times).Select(i => Running(40 * i, $"run{i}")).ToArray();
            Prepared turn = host.Prepare("picture", "p");
            var largest = new SamplingConfig { Temperature = 1f, TopK = 1, TopP = 1f, RepetitionPenalty = 1f, IgnoreEos = true };   // (drawn from the logits)
            var picture = new SequenceState("p", turn.Tokens, Reply, 16, largest, mediaSpans: turn.Spans, cacheScope: "picture");
            var logits = new float[Reply][];
            host.Engine.ScheduledForTests = _ =>
            {
                if (picture.LastLogits is { } row && picture.NumComputedTokens >= turn.Tokens.Count)
                    logits[picture.NumComputedTokens - turn.Tokens.Count] = (float[])row.Clone();
            };
            if (full)
                host.Model.ForwardAllocationFailureForTests = (ids, counts) => picture.OutputTokens.Count >= after && host.Model.RunningSlotCountForTests > 1
                    && (picture.PreemptionCount == 0 ? counts.All(c => c == 1) : picture.PreemptionCount < times && ids.Contains("p"));
            InferenceRequestHandle[] running = others.Select(r => host.Engine.SubmitRequest(r)).ToArray();
            foreach (InferenceRequestHandle handle in running)
                await foreach (int _ in handle.Tokens.ReadAllAsync()) break;
            await host.Finish(picture);
            foreach (InferenceRequestHandle handle in running) await handle.Completion.WaitAsync(TimeSpan.FromMinutes(2));
            Assert.Equal(Reply, picture.OutputTokens.Count);
            return (logits, picture.PreemptionCount);
        }
        var plain = await Serve(full: false);
        var again = await Serve(full: true);
        Assert.Equal((0, times), (plain.Preemptions, again.Preemptions));
        double[] apart = plain.Logits.Zip(again.Logits, (x, y) => Math.Sqrt(x.Zip(y, (a, b) => (double)(a - b) * (a - b)).Sum() / x.Sum(a => (double)a * a))).ToArray();
        _output.WriteLine($"{TestGates.PinnedGgmlBackend}, after {after} tokens, {times} times: {string.Join(" ", apart.Select(d => d.ToString("E1")))}");
        // Relative L2. With the step's rows at a text's positions: 4.6e-2 to 6.4e-2, on the CPU and on Metal. With them at their own: at
        // most 5.4e-5 on the CPU and 1.06e-3 on Metal. ggml's Metal product takes both operands in F16 for many rows and not for one: a
        // prompt and eight tokens in one step are 7.5e-4 to 1.1e-3 from one token at a time there, for a text and without any wait too.
        double limit = TestGates.PinnedGgmlBackend == BackendType.GgmlMetal ? 5e-3 : 1e-3;
        Assert.All(apart, distance => Assert.InRange(distance, 0, limit));
    }

    /// <summary>The picture is encoded, and a step of its prompt - the text before it, its own rows - finds no memory for its graph: the
    /// finished conversations' copies make its room; beside a running request it gives its slot back, once, and is answered when that
    /// one has finished; alone it is refused with the numbers. The conversation it continues is kept each time, and a text turn of it
    /// answers as if no picture had been sent.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public async Task APicturesPromptStepWithoutMemoryTakesIdleRoomWaitsOrIsRefused()
    {
        const int Reply = 600;
        List<int> expected = await Reference(BackendType.GgmlCuda, async h => await h.Turn("a", 40, 0), "a"), textTurn, alone,
            afterText = await Reference(BackendType.GgmlCuda, async h => await h.Turn("a", 40, 0), "a", text: 600);
        using (var roomy = new Host(this, BackendType.GgmlCuda))
        {
            await roomy.Turn("a", 40, 0);
            textTurn = (await roomy.Turn("a", 5, 9)).Reply;
            SequenceState reference = Running(Reply);
            await roomy.Finish(reference);
            alone = reference.OutputTokens.ToList();
        }

        using var host = new Host(this, BackendType.GgmlCuda);
        await host.Turn("b", 40, 1);
        await host.Turn("a", 40, 0);
        var refusedOnce = new HashSet<int>();
        host.Model.ForwardAllocationFailureForTests = (ids, rows) => ids.Contains("idle") && rows[0] > 1 && refusedOnce.Add(rows[0]);
        (List<int> reply, int reused) = await host.Answer(host.Prepare("a", "idle", text: 600));
        Assert.Equal(2, refusedOnce.Count);   // 512 rows of text, the rest with the picture
        Assert.True(host.Model.IdleRoomStages[4] > 0, "no conversation gave up its copies");
        Assert.Equal(afterText, reply);
        Assert.True(reused >= 40, $"the picture's turn resumed at {reused}");

        // Beside a running request.
        using var full = new Host(this, BackendType.GgmlCuda);
        await full.Turn("a", 40, 0);
        var picture = full.Prepare("a", "beside");
        SequenceState run = Running(Reply);
        InferenceRequestHandle running = full.Engine.SubmitRequest(run);
        await foreach (int _ in running.Tokens.ReadAllAsync()) break;
        int refused = 0;
        full.Model.ForwardAllocationFailureForTests = (ids, _) => ids.Contains("beside") && !run.Status.IsFinished() && ++refused > 0;
        (reply, reused) = await full.Answer(picture);
        Assert.Equal(3, refused);   // the step, and its two tries on idle state: one admission
        Assert.True(running.Completion.IsCompleted, "the picture was answered while the running request held the memory");
        Assert.Equal(alone, run.OutputTokens);
        Assert.Equal(expected, reply);
        Assert.True(reused >= 40, $"the picture's turn resumed at {reused}");

        // Alone.
        using var last = new Host(this, BackendType.GgmlCuda);
        await last.Turn("a", 40, 0);
        last.Model.ForwardAllocationFailureForTests = (ids, _) => ids.Contains("alone");
        Exception error = await Assert.ThrowsAnyAsync<Exception>(() => last.Answer(last.Prepare("a", "alone")));
        Assert.True(DeviceMemoryRefusal.TryDescribe(error, out string reason), error.ToString());
        Assert.Contains("MiB free", reason);
        last.Model.ForwardAllocationFailureForTests = null;
        (reply, reused, int before) = await last.Turn("a", 5, 9);
        Assert.True(reused >= before - 1, $"the conversation resumed at {reused} of {before}");
        Assert.Equal(textTurn, reply);
        foreach (Host h in new[] { host, full, last }) Assert.Empty(PrefixTreeInvariantChecker.CheckOnce(h.Engine.RadixCache!.Tree));
    }

    // ---------------------------------------------------------------- refused

    /// <summary>A picture the device has no memory for beside no other request is refused with what its encoder needs and what is
    /// free, as the server answers 507 with; nothing it could not use is released for it; one that no device of this size could
    /// hold does not wait for a running request either; and the next requests, the same picture's too, are served as ever.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public async Task APictureThatCannotFitIsRefusedWithTheNumbersAndTheNextIsAnswered()
    {
        List<int> expected = await Reference(BackendType.GgmlCuda);
        using var host = new Host(this, BackendType.GgmlCuda);
        await host.Turn("a", 40, 0);
        int kept = host.OnDevice;
        StandardDecoderModel.HostMemoryAvailableForTests.Value = 64 * MB;

        // Refused an allocation nothing here makes room for: the conversation stays where it is.
        host.Model.DeviceMemoryProbe = () => (600 * MB, 16 * GB);
        host.EncoderFails = () => Refused(3000);
        var refused = Assert.Throws<DeviceMemoryExhaustedException>(() => host.Prepare("picture", "large"));
        Assert.Equal((3128 * MB, 600 * MB), (refused.NeededBytes, refused.FreeBytes));
        Assert.Contains("large's pictures or recordings needs at least 3,128 MiB of device memory, and the device has 600 MiB free of 16,384", refused.Message);
        Assert.True(DeviceMemoryRefusal.TryDescribe(new InvalidOperationException("prepare", refused), out string reason));
        Assert.Equal(refused.Message, reason);

        // A device too full to start a run, whatever is given back.
        host.Model.DeviceMemoryProbe = () => (46 * MB, 16 * GB);
        host.EncoderFails = () => throw new InvalidOperationException("the encoder ran on a full device");
        refused = Assert.Throws<DeviceMemoryExhaustedException>(() => host.Prepare("picture", "full"));
        Assert.Equal((128 * MB, 46 * MB), (refused.NeededBytes, refused.FreeBytes));
        Assert.Equal((kept, 0, 0), (host.OnDevice, host.Model.IdleRoomStages[4], host.Model.IdleRoomStages[5]));

        // Beside a running request: an allocation larger than the device.
        host.Model.DeviceMemoryProbe = () => (600 * MB, 16 * GB);
        host.EncoderFails = () => Refused(20000);
        SequenceState run = Running(400);
        InferenceRequestHandle running = host.Engine.SubmitRequest(run);
        await foreach (int _ in running.Tokens.ReadAllAsync()) break;
        refused = Assert.Throws<DeviceMemoryExhaustedException>(() => host.Prepare("picture", "huge"));
        Assert.Equal(20128 * MB, refused.NeededBytes);
        Assert.Equal(0, host.Model.MediaWaits);
        await running.Completion.WaitAsync(TimeSpan.FromMinutes(2));
        Assert.Equal(400, run.OutputTokens.Count);

        host.EncoderFails = null;
        host.Model.DeviceMemoryProbe = () => (64 * GB, 64 * GB);
        Assert.Equal(expected, (await host.Answer(host.Prepare("picture", "p"))).Reply);
        Assert.True((await host.Turn("a", 5, 9)).Reused >= 40);
        Assert.Empty(PrefixTreeInvariantChecker.CheckOnce(host.Engine.RadixCache!.Tree));
    }

    /// <summary>A model that keeps nothing of finished requests on a device has nothing to give back: its encoder's failure for want of
    /// memory is the same refusal, and any other failure stays what it is.</summary>
    [Fact]
    public async Task AModelWithNothingToGiveBackRefusesWithTheSameError()
    {
        List<int> expected = await Reference(BackendType.Cpu);
        using var host = new Host(this, BackendType.Cpu);
        int runs = 0;
        host.EncoderFails = () => { runs++; return "out of memory"; };
        var refused = Assert.Throws<DeviceMemoryExhaustedException>(() => host.Prepare("picture", "p"));
        Assert.True(DeviceMemoryRefusal.TryDescribe(refused, out _));
        Assert.Equal((1, -1L), (runs, refused.FreeBytes));

        host.EncoderFails = () => "a node has no kernel";
        Assert.Contains("a node has no kernel", Assert.Throws<InvalidOperationException>(() => host.Prepare("picture", "p")).Message);

        host.EncoderFails = null;
        Assert.Equal(expected, (await host.Answer(host.Prepare("picture", "p"))).Reply);
    }
}
