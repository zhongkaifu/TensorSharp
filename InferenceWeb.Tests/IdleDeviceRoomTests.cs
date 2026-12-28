// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// On a GGML device whose copies are mirrors of host tensors (ggml_cuda, ggml_vulkan) a request's slot takes back what no running
// request uses before it is allocated, a lone request's too, in a fixed order and only as much as it lacks (pooled slots, graphs,
// then the least recently used conversations: to the host where it has room, else released); a request whose slot still finds no
// memory is refused with the numbers and the next one runs. The device's readings are the tests' stand-ins (DeviceMemoryProbe),
// the copies are the device's own. Gemma 4 26B-A4B at a 131,072-token window on a 24 GB card failed the third 126K-token prompt of
// a launch with a bare HTTP 500, 2.8 GB of its memory in a cache no request used and the earlier conversations' copies beside it.
using Microsoft.Extensions.Logging.Abstractions;

using InferenceWeb.Tests.PrefixCache.Fakes;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Scheduling.PrefixCache;

namespace InferenceWeb.Tests;

public sealed class IdleDeviceRoomTests : IDisposable
{
    private const long MB = 1L << 20, GB = 1L << 30;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-idle-room-" + Guid.NewGuid().ToString("N"));
    private readonly int[] _prompt = Enumerable.Range(0, 37).Select(i => 41 + (i * 7) % 90).ToArray();
    private readonly int[] _tail = { 71, 72, 73 };
    private readonly long? _hostMemory = StandardDecoderModel.HostMemoryAvailableForTests.Value;

    public IdleDeviceRoomTests()
    {
        Directory.CreateDirectory(_dir);
        StandardDecoderModel.HostMemoryAvailableForTests.Value = 1L << 50;   // the host has room for any conversation's rows
    }

    public void Dispose()
    {
        StandardDecoderModel.HostMemoryAvailableForTests.Value = _hostMemory;
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private Qwen35RuntimeModel Create(BackendType backend)
    {
        using var dtype = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        string path = Path.Combine(_dir, "q35-dense.gguf");
        if (!File.Exists(path)) new Qwen35DenseSyntheticModelBuilder { Layers = 8, UntiedOutput = true }.Write(path);
        var model = new Qwen35RuntimeModel(path, backend, 1, null, 1);
        model.DeviceMemoryProbe = () => (64 * GB, 64 * GB);
        return model;
    }

    private void Prompt(Qwen35RuntimeModel model, string id, int reserve = 64)
    {
        var unified = (IUnifiedBatchModel)model;
        Assert.Equal(0, unified.EnsureSequenceSlot(id, reserve));
        Assert.True(unified.TryForwardUnified(new[] { id }, new[] { _prompt }, new[] { 0 }, new float[1][]));
    }

    private void Finish(Qwen35RuntimeModel model, string key, int reserve = 64)
    {
        Prompt(model, key, reserve);
        Assert.True(model.RetainSequenceCacheAs(key, key));
        Assert.True(model.RetainedDeviceBytesForTests(key) > 0, $"{key}'s copies are not on the device");
    }

    /// <summary>The logits of the tail's tokens after the prompt, each a step of its own, on <paramref name="id"/>'s slot.</summary>
    private List<int[]> Continue(Qwen35RuntimeModel model, string id)
    {
        var rows = new List<int[]>();
        var logits = new float[1][];
        for (int i = 0; i < _tail.Length; i++)
        {
            Assert.True(((IUnifiedBatchModel)model).TryForwardUnified(new[] { id }, new[] { new[] { _tail[i] } }, new[] { _prompt.Length + i }, logits));
            rows.Add(logits[0].Select(BitConverter.SingleToInt32Bits).ToArray());
        }
        return rows;
    }

    /// <summary>What a request alone on a device with room answers: the reference of every continuation here, bit for bit.</summary>
    private List<int[]> Reference(BackendType backend, int reserve = 64)
    {
        using Qwen35RuntimeModel model = Create(backend);
        Prompt(model, "reference", reserve);
        return Continue(model, "reference");
    }

    private static int OnDevice(Qwen35RuntimeModel model) => model.RetainedPayloadKeys.Count(k => model.RetainedDeviceBytesForTests(k) > 0);

    // ---------------------------------------------------------------- the primary cache

    [GgmlFact(BackendType.GgmlCuda)]
    public void ThePrimaryStartsAtAFreshSlotAndHoldsNothingAfterTheWarmUpOnCuda() => AssertPrimaryHoldsNoDeviceMemory(BackendType.GgmlCuda);

    [GgmlFact(BackendType.GgmlVulkan)]
    public void ThePrimaryStartsAtAFreshSlotAndHoldsNothingAfterTheWarmUpOnVulkan() => AssertPrimaryHoldsNoDeviceMemory(BackendType.GgmlVulkan);

    /// <summary>At an explicit window (what MAX_CONTEXT=4096 answers: the whole window) the primary cache starts at a fresh slot's
    /// 512 cells, while the expert placement still reserves the window's caches; the warm-up's copies of it go back to the device
    /// before the first request, whose pooled slot stays warm; and a forward on it afterwards answers as an unwarmed model's.
    /// Allocated whole, it held a second slot of the window no request used.</summary>
    private void AssertPrimaryHoldsNoDeviceMemory(BackendType backend)
    {
        int? initial = StandardDecoderModel.InitialCacheLengthForTests.Value;
        StandardDecoderModel.InitialCacheLengthForTests.Value = 4096;
        try
        {
            using Qwen35RuntimeModel cold = Create(backend), model = Create(backend);
            Assert.Equal(512, model.PrimaryCacheCapacityForTests);
            Assert.Equal(4096, model.MaxContextLength);
            long planned = model.PlannedCacheBytesForTests;
            Assert.Equal(0, ((IUnifiedBatchModel)model).EnsureSequenceSlot("window", 4096));
            Assert.Equal(planned, model.SlotCacheBytesForTests("window"));   // the plan's reserve is a request's slot at the window
            model.OnSequenceReleased("window");

            model.WarmUpKernels();
            Assert.Equal(0, model.PrimaryDeviceBytesForTests);
            Assert.True(model.SlotPoolForTests.Pooled > 0, "the warm-up keeps a slot for the first request");

            float[] warmed = (float[])model.Forward(_prompt).Clone();
            Assert.Equal(cold.Forward(_prompt), warmed);
            Assert.True(model.PrimaryDeviceBytesForTests > 0);
        }
        finally { StandardDecoderModel.InitialCacheLengthForTests.Value = initial; }
    }

    // ---------------------------------------------------------------- room for a lone request

    [GgmlFact(BackendType.GgmlCuda)]
    public void ALoneRequestMovesOnlyTheOldestConversationsItNeedsToTheHostOnCuda() => AssertOldestMoveToTheHost(BackendType.GgmlCuda);

    [GgmlFact(BackendType.GgmlVulkan)]
    public void ALoneRequestMovesOnlyTheOldestConversationsItNeedsToTheHostOnVulkan() => AssertOldestMoveToTheHost(BackendType.GgmlVulkan);

    /// <summary>A lone request's slot takes a pooled slot's copies first, then the oldest conversations' - their rows stay on the
    /// host, nothing is reported to the prefix cache - and stops once it fits: the newest conversation keeps its copies. One moved
    /// to the host continues bit for bit as if it had stayed. (Before, a lone request took nothing back.)</summary>
    private void AssertOldestMoveToTheHost(BackendType backend)
    {
        List<int[]> expected = Reference(backend);
        using Qwen35RuntimeModel model = Create(backend);
        var sink = new RecordingPayloadSink();
        model.AttachPrefixCache(sink);
        foreach (string key in new[] { "k0", "k1", "k2" }) Finish(model, key);
        Prompt(model, "pooled");
        model.OnSequenceReleased("pooled");
        Assert.Equal(1, model.SlotPoolForTests.Pooled);

        model.DeviceMemoryProbe = () => (OnDevice(model) <= 1 ? 8 * GB : 16 * MB, 16 * GB);
        Prompt(model, "lone", reserve: 4096);

        Assert.Equal(new long[] { 0, 0 }, new[] { model.RetainedDeviceBytesForTests("k0"), model.RetainedDeviceBytesForTests("k1") });
        Assert.True(model.RetainedDeviceBytesForTests("k2") > 0, "the newest conversation was moved though the slot already fit");
        Assert.Equal((1, 2, 0), (model.IdleRoomStages[2], model.IdleRoomStages[4], model.IdleRoomStages[5]));
        Assert.Empty(sink.Reports);
        Assert.Equal(new[] { "k0", "k1", "k2" }, model.RetainedPayloadKeys.OrderBy(k => k, StringComparer.Ordinal));

        model.DeviceMemoryProbe = () => (64 * GB, 64 * GB);
        model.OnSequenceReleased("lone");
        Assert.True(model.TryRebindRetainedCache("k0", "next"));
        Assert.Equal(_prompt.Length, ((IUnifiedBatchModel)model).EnsureSequenceSlot("next", 64));
        Assert.Equal(expected, Continue(model, "next"));
    }

    [GgmlFact(BackendType.GgmlCuda)]
    public void WhereTheHostHasNoRoomTheOldestConversationIsReleasedOnCuda() => AssertOldestReleased(BackendType.GgmlCuda);

    [GgmlFact(BackendType.GgmlVulkan)]
    public void WhereTheHostHasNoRoomTheOldestConversationIsReleasedOnVulkan() => AssertOldestReleased(BackendType.GgmlVulkan);

    /// <summary>Within a memory limit that has no room for a conversation's rows, making room releases the least recently used
    /// conversation, tells the prefix cache, and stops there; the others keep their copies and their rows.</summary>
    private void AssertOldestReleased(BackendType backend)
    {
        List<int[]> expected = Reference(backend);
        using Qwen35RuntimeModel model = Create(backend);
        var sink = new RecordingPayloadSink();
        model.AttachPrefixCache(sink);
        foreach (string key in new[] { "k0", "k1", "k2" }) Finish(model, key);
        StandardDecoderModel.HostMemoryAvailableForTests.Value = 64 * MB;

        model.DeviceMemoryProbe = () => (OnDevice(model) <= 2 ? 8 * GB : 16 * MB, 16 * GB);
        Prompt(model, "lone", reserve: 4096);

        Assert.Equal(new[] { ("k0", InvalidationReason.NativeSlotReclaimed) }, sink.Reports);
        Assert.Equal(new[] { "k1", "k2" }, model.RetainedPayloadKeys.OrderBy(k => k, StringComparer.Ordinal));
        Assert.Equal(2, OnDevice(model));
        Assert.Equal((0, 1), (model.IdleRoomStages[4], model.IdleRoomStages[5]));
        Assert.True(model.TryRebindRetainedCache("k1", "next"));
        Assert.Equal(expected, Continue(model, "next"));
    }

    [GgmlFact(BackendType.GgmlCuda)]
    public void ARunningReplysStepReleasesOnlyTheConversationsItNeedsOnCuda() => AssertStepReleasesOldest(BackendType.GgmlCuda);

    [GgmlFact(BackendType.GgmlVulkan)]
    public void ARunningReplysStepReleasesOnlyTheConversationsItNeedsOnVulkan() => AssertStepReleasesOldest(BackendType.GgmlVulkan);

    /// <summary>A lone request's next token finds no memory for its graph while kept conversations hold the device and the host has
    /// no room for their rows: the least recently used ones go, as many as the step lacks, and the reply goes on to the logits of
    /// one with room. Tried only with what the host could take, the step failed and the request with it.</summary>
    private void AssertStepReleasesOldest(BackendType backend)
    {
        List<int[]> expected = Reference(backend);
        using Qwen35RuntimeModel model = Create(backend);
        var sink = new RecordingPayloadSink();
        model.AttachPrefixCache(sink);
        foreach (string key in new[] { "k0", "k1", "k2" }) Finish(model, key);
        Prompt(model, "lone");
        StandardDecoderModel.HostMemoryAvailableForTests.Value = 64 * MB;
        model.DeviceMemoryProbe = () => (OnDevice(model) <= 2 ? 8 * GB : 16 * MB, 16 * GB);
        int refused = 0;
        model.GraphAllocationFailureForTests = (_, _) => OnDevice(model) > 2 && ++refused > 0;

        Assert.Equal(expected, Continue(model, "lone"));

        Assert.Equal(2, refused);   // the step, and once more with what the host could take given back
        Assert.Equal(new[] { ("k0", InvalidationReason.NativeSlotReclaimed) }, sink.Reports);
        Assert.Equal(new[] { "k1", "k2" }, model.RetainedPayloadKeys.OrderBy(k => k, StringComparer.Ordinal));
    }

    [GgmlFact(BackendType.GgmlCuda)]
    public void ACheckpointWhoseFileIsStillToBeWrittenIsReleasedLastOnCuda() => AssertCheckpointWithoutFileReleasedLast(BackendType.GgmlCuda);

    [GgmlFact(BackendType.GgmlVulkan)]
    public void ACheckpointWhoseFileIsStillToBeWrittenIsReleasedLastOnVulkan() => AssertCheckpointWithoutFileReleasedLast(BackendType.GgmlVulkan);

    /// <summary>The prefix cache writes a checkpoint's file while no request runs, so the least recently used payload may be one that
    /// has none yet: the next one goes in its place, and it goes as the last where the device lacks all of them.</summary>
    private void AssertCheckpointWithoutFileReleasedLast(BackendType backend)
    {
        foreach ((int fits, string[] released) in new[] { (2, new[] { "k1" }), (0, new[] { "k1", "k2", "k0" }) })
        {
            StandardDecoderModel.HostMemoryAvailableForTests.Value = 1L << 50;
            using Qwen35RuntimeModel model = Create(backend);
            var sink = new RecordingPayloadSink { WithoutFile = { "k0" } };
            model.AttachPrefixCache(sink);
            foreach (string key in new[] { "k0", "k1", "k2" }) Finish(model, key);
            StandardDecoderModel.HostMemoryAvailableForTests.Value = 64 * MB;

            model.DeviceMemoryProbe = () => (OnDevice(model) <= fits ? 8 * GB : 16 * MB, 16 * GB);
            Prompt(model, "lone", reserve: 4096);

            Assert.Equal(released, sink.Reports.Select(report => report.Key));
            Assert.Equal((0, released.Length), (model.IdleRoomStages[4], model.IdleRoomStages[5]));
        }
    }

    /// <summary>A conversation used since - cloned for a request - is no longer the oldest, and the state a request's slot was
    /// cloned from is never released for that request, whatever the device lacks: not for the clone's own room, not when the
    /// request's slot grows.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void TheStateARequestContinuesIsNeverReleasedForIt()
    {
        List<int[]> expected = Reference(BackendType.GgmlCuda, reserve: 4096);
        using Qwen35RuntimeModel model = Create(BackendType.GgmlCuda);
        var sink = new RecordingPayloadSink();
        model.AttachPrefixCache(sink);
        foreach (string key in new[] { "k0", "k1" }) Finish(model, key);
        StandardDecoderModel.HostMemoryAvailableForTests.Value = 64 * MB;
        model.DeviceMemoryProbe = () => (16 * MB, 16 * GB);   // short whatever goes

        Assert.True(model.TryCloneRetainedCache("k0", "next"));
        Assert.Equal(new[] { ("k1", InvalidationReason.NativeSlotReclaimed) }, sink.Reports);
        model.PooledSlotMoveDisabledForTests = true;
        Assert.Equal(_prompt.Length, ((IUnifiedBatchModel)model).EnsureSequenceSlot("next", 4096));
        Assert.True(model.SlotCapacityForTests("next") >= 4096);
        Assert.Equal(new[] { "k0" }, model.RetainedPayloadKeys);
        Assert.Single(sink.Reports);
        Assert.Equal(expected, Continue(model, "next"));

        // Another request's room takes it, once nothing runs on its copy.
        model.OnSequenceReleased("next");
        Prompt(model, "other", reserve: 8192);
        Assert.Empty(model.RetainedPayloadKeys);
    }

    [GgmlFact(BackendType.GgmlCuda)]
    public void AStateThatLentItsFirstRowsGoesForTheRequestThatTookThemOnCuda() => AssertLenderReleased(BackendType.GgmlCuda);

    [GgmlFact(BackendType.GgmlVulkan)]
    public void AStateThatLentItsFirstRowsGoesForTheRequestThatTookThemOnVulkan() => AssertLenderReleased(BackendType.GgmlVulkan);

    /// <summary>A request that copied the first rows of another conversation has all it needs of that state. Its own slot's growth
    /// takes the state's room as any other's, the least recently used first, beside a running request too; only a copy of the better
    /// part counts as a use. Kept as the state that the request continues, it had made the request wait until a running one
    /// ended.</summary>
    private void AssertLenderReleased(BackendType backend)
    {
        string path = Path.Combine(_dir, "mistral3.gguf");
        if (!File.Exists(path)) new DenseDecoderSyntheticModelBuilder { Architecture = "mistral3", LayerCount = 4 }.Write(path);
        foreach ((int common, int fits, string[] released) in new[]
            { (40, 1, new[] { "lender" }), (40, 0, new[] { "lender", "newer" }), (400, 1, new[] { "newer" }), (400, 0, new[] { "newer", "lender" }) })
        {
            StandardDecoderModel.HostMemoryAvailableForTests.Value = 1L << 50;
            using var model = new Mistral3Model(path, backend, 1, null, 1);
            var sink = new RecordingPayloadSink();
            model.AttachPrefixCache(sink);
            model.DeviceMemoryProbe = () => (64 * GB, 64 * GB);
            model.RetainedPayloadBytesForTests = _ => 4 * GB;
            int[] told = Enumerable.Range(0, 600).Select(i => 5 + (i * 37) % 230).ToArray();
            foreach (string id in new[] { "lender", "newer", "run" })
            {
                Assert.Equal(0, model.EnsureSequenceSlot(id, told.Length));
                Assert.True(model.TryForwardUnified(new[] { id }, new[] { told }, new[] { 0 }, new float[1][]));
                if (id != "run") Assert.True(model.RetainSequenceCacheAs(id, id));
            }
            Assert.True(model.TryCloneRetainedCache("lender", "next", common, 0));
            StandardDecoderModel.HostMemoryAvailableForTests.Value = 64 * MB;
            model.DeviceMemoryProbe = () => (model.RetainedPayloadKeys.Count(k => model.RetainedDeviceBytesForTests(k) > 0) <= fits ? 8 * GB : 16 * MB, 16 * GB);
            Assert.Equal(common, model.EnsureSequenceSlot("next", 4096));
            Assert.Equal(released, sink.Reports.Select(report => report.Key));
        }
    }

    /// <summary>Beside a running request, conversations go only where that reaches the room: short of it the new request waits with
    /// every one kept, and the prefix cache is asked for none (a conversation whose rows are on the host gives the device nothing
    /// by going).</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void BesideARunningRequestConversationsAreNotReleasedForNothing()
    {
        using Qwen35RuntimeModel model = Create(BackendType.GgmlCuda);
        var sink = new RecordingPayloadSink();
        model.AttachPrefixCache(sink);
        Prompt(model, "run");
        Finish(model, "k0");
        StandardDecoderModel.HostMemoryAvailableForTests.Value = 64 * MB;
        model.DeviceMemoryProbe = () => (16 * MB, 16 * GB);

        Assert.Throws<SequenceSlotUnavailableException>(() => ((IUnifiedBatchModel)model).EnsureSequenceSlot("second", 4096));
        Assert.Empty(sink.Reports);
        Assert.Equal(1, OnDevice(model));
        Assert.True(model.DeviceSlotDeficitBytes > 0);
        Assert.Equal(0, model.QueryHostMemoryDeficitBytes());
        Assert.Equal(new[] { "k0" }, model.RetainedPayloadKeys);
        Assert.True(((IUnifiedBatchModel)model).TryForwardUnified(new[] { "run" }, new[] { new[] { 7 } }, new[] { _prompt.Length }, new float[1][]));

        // A byte short of a fresh slot's room, which the conversation covers: it goes, and the request runs beside the other.
        model.DeviceMemoryProbe = () => (0, 16 * GB);
        long room = model.DeviceSlotDeficitBytes;
        model.DeviceMemoryProbe = () => (OnDevice(model) == 0 ? 8 * GB : room - 1, 16 * GB);
        Assert.Equal(0, ((IUnifiedBatchModel)model).EnsureSequenceSlot("second", 64));
        Assert.Equal(new[] { ("k0", InvalidationReason.NativeSlotReclaimed) }, sink.Reports);
        Assert.Equal(1, model.IdleRoomStages[5]);
    }

    /// <summary>A kept conversation whose rows went to the host needs its room again when its next turn takes it: made for a lone
    /// turn, waited for beside running requests.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void AConversationBackFromTheHostHasItsRoomMade()
    {
        List<int[]> expected = Reference(BackendType.GgmlCuda);
        using Qwen35RuntimeModel model = Create(BackendType.GgmlCuda);
        model.AttachPrefixCache(new RecordingPayloadSink());
        var unified = (IUnifiedBatchModel)model;
        Finish(model, "k0");
        Finish(model, "k1");
        model.DeviceMemoryProbe = () => (OnDevice(model) <= 1 ? 8 * GB : 16 * MB, 16 * GB);
        Prompt(model, "lone", reserve: 4096);
        Assert.Equal(0, model.RetainedDeviceBytesForTests("k0"));

        // Beside the running request, on a full device: it waits, its rows where they were.
        model.DeviceMemoryProbe = () => (16 * MB, 16 * GB);
        Assert.True(model.TryRebindRetainedCache("k0", "next"));
        Assert.Throws<SequenceSlotUnavailableException>(() => unified.EnsureSequenceSlot("next", 64));
        Assert.Equal(_prompt.Length, model.SlotLengthForTests("next"));

        // Alone, the other conversation makes room for it.
        model.OnSequenceReleased("lone");
        model.DeviceMemoryProbe = () => (OnDevice(model) == 0 ? 8 * GB : 16 * MB, 16 * GB);
        Assert.Equal(_prompt.Length, unified.EnsureSequenceSlot("next", 64));
        Assert.Equal(0, model.RetainedDeviceBytesForTests("k1"));
        Assert.Equal(expected, Continue(model, "next"));
    }

    /// <summary>An optional checkpoint's room comes from what belongs to no conversation, then from moving the oldest
    /// conversations' rows to the host, only where what they hold on the device covers it: out of reach it is declined, every one
    /// left where it was, and the prefix cache gives up none to ask again. Each continues bit for bit from where it is.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void AnOptionalCheckpointMovesConversationsAndReleasesNone()
    {
        List<int[]> expected = Reference(BackendType.GgmlCuda);
        using Qwen35RuntimeModel model = Create(BackendType.GgmlCuda);
        var sink = new RecordingPayloadSink();
        var cache = (IPrefixCacheModel)model;
        cache.AttachPrefixCache(sink);
        string[] keys = { "k0", "k1", "k2" };
        foreach (string key in keys) Finish(model, key);
        Prompt(model, "run", reserve: 4096);

        model.RetainedPayloadBytesForTests = _ => MB;
        model.DeviceMemoryProbe = () => (16 * MB, 16 * GB);
        Assert.True(cache.MakesRoomForCaptures);
        Assert.False(cache.TryCaptureCopy("run", "declined", out _));
        Assert.Equal(1, model.CheckpointsDeclinedForRoom);
        Assert.Equal((3, 0), (OnDevice(model), model.IdleRoomStages[4]));

        model.RetainedPayloadBytesForTests = _ => 4 * GB;
        model.DeviceMemoryProbe = () => (OnDevice(model) <= 1 ? 8 * GB : 16 * MB, 16 * GB);
        Assert.True(cache.TryCaptureCopy("run", "taken", out _));
        Assert.Equal((2, 0), (model.IdleRoomStages[4], model.IdleRoomStages[5]));
        Assert.Equal(new[] { true, true, false }, keys.Select(k => model.RetainedDeviceBytesForTests(k) == 0));
        Assert.Empty(sink.Reports);
        Assert.Equal(new[] { "k0", "k1", "k2", "taken" }, model.RetainedPayloadKeys.OrderBy(k => k, StringComparer.Ordinal));

        model.DeviceMemoryProbe = () => (64 * GB, 64 * GB);
        foreach (string key in keys)
        {
            Assert.True(model.TryRebindRetainedCache(key, "next-" + key));
            Assert.Equal(_prompt.Length, ((IUnifiedBatchModel)model).EnsureSequenceSlot("next-" + key, 64));
            Assert.Equal(expected, Continue(model, "next-" + key));
        }
    }

    /// <summary>Three conversations, a longer prompt of a fourth on the device they fill, then two more turns of each: every turn
    /// resumes at the last token its conversation computed, from a state that went to the host and comes back, and answers as on a
    /// device with room. The long prompt's optional checkpoint had released the oldest conversations instead, and each later turn's
    /// own checkpoint the next one in line just before its turn: three 40K-token conversations of Gemma 4 26B-A4B on a 24 GB card
    /// prefilled again, 11 s each, after one 90K-token prompt.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public async Task AfterALongPromptOnAFullDeviceEveryConversationResumes()
        => Assert.Equal(await ConverseAroundALongPrompt(full: false), await ConverseAroundALongPrompt(full: true));

    /// <summary>The answers of three conversations' turns, a longer prompt after the first of each; with <paramref name="full"/>
    /// on a stand-in device that has room for a new slot beside four of a conversation's states.</summary>
    private async Task<List<int[]>> ConverseAroundALongPrompt(bool full)
    {
        using Qwen35RuntimeModel model = Create(BackendType.GgmlCuda);
        var config = new SchedulerConfig
        {
            MaxNumBatchedTokens = 512, MaxNumRunningSequences = 4, NumBlocks = 512, BlockSize = 16, EnablePrefixCaching = true,
            StopRepetition = false,
        };
        using var engine = new InferenceEngine(model, config, NullLogger.Instance);
        var answers = new List<int[]>();
        var seen = new Dictionary<string, int[]>();
        async Task Turn(string scope, int tokens, int seed)
        {
            int[] before = seen.GetValueOrDefault(scope, Array.Empty<int>());
            var random = new Random(seed);
            int[] prompt = before.Concat(Enumerable.Range(0, tokens).Select(_ => 41 + random.Next(90))).ToArray();
            var request = new SequenceState($"{scope}-{prompt.Length}", prompt, 4, 16, SamplingConfig.Greedy, cacheScope: scope);
            await engine.SubmitRequest(request).Completion.WaitAsync(TimeSpan.FromMinutes(2));
            await engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromMinutes(1));
            // (The reply's last token was sampled, not computed.)
            Assert.True(request.PrefixCacheReusedTokens >= before.Length - 1,
                $"{request.RequestId} resumed at {request.PrefixCacheReusedTokens} of the {before.Length} tokens its conversation had seen");
            answers.Add(request.OutputTokens.ToArray());
            seen[scope] = prompt.Concat(request.OutputTokens).ToArray();
        }

        await Turn("a", 100, 1);
        long state = model.RetainedPayloadKeys.Max(model.RetainedDeviceBytesForTests);
        long beside = TensorSharp.GGML.GgmlBasicOps.DeviceCopyCacheResidentBytes() - model.RetainedPayloadKeys.Sum(model.RetainedDeviceBytesForTests);
        Assert.True(state > 0, "the first turn left nothing on the device");
        // What the copies really hold, scaled so that one state is far more than the room a slot wants beside its own bytes.
        long Scaled(long bytes) => (long)(bytes * (3.0 * GB / state));
        if (full)
        {
            model.RetainedPayloadBytesForTests = key => Scaled(model.RetainedDeviceBytesForTests(key));
            model.DeviceMemoryProbe = () => (Math.Max(0, 14 * GB - Scaled(TensorSharp.GGML.GgmlBasicOps.DeviceCopyCacheResidentBytes() - beside)), 24 * GB);
        }
        await Turn("b", 100, 2);
        await Turn("c", 100, 3);
        await Turn("long", 1300, 4);
        int moved = model.IdleRoomStages[4];
        for (int turn = 1; turn <= 2; turn++)
            foreach (string scope in new[] { "a", "b", "c" }) await Turn(scope, 12, 4 + turn);

        // The device was short of room up to the long prompt's checkpoint, and again for the turns after it.
        if (full) Assert.True(moved > 0 && model.IdleRoomStages[4] > moved, $"moved to the host: {moved}, then {model.IdleRoomStages[4] - moved}");
        else Assert.Equal(0, model.IdleRoomStages[4]);
        Assert.Equal((0, 0), (model.IdleRoomStages[5], model.CheckpointsDeclinedForRoom));
        PrefixTree tree = engine.RadixCache!.Tree;
        Assert.Empty(PrefixTreeInvariantChecker.CheckOnce(tree));
        var kept = new HashSet<string>(model.RetainedPayloadKeys, StringComparer.Ordinal);
        Assert.All(tree.PayloadKeys, key => Assert.Contains(key, kept));
        return answers;
    }

    // ---------------------------------------------------------------- refused

    /// <summary>A lone request whose slot the device has no memory for, with everything idle given back, is refused before any of
    /// it ran with the bytes it needs and the bytes free, holds nothing afterwards, and the next request runs as ever. Before, its
    /// first step failed inside a native call.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void ALoneRequestThatCannotFitIsRefusedWithTheNumbersAndTheNextRuns()
    {
        List<int[]> expected = Reference(BackendType.GgmlCuda);
        using Qwen35RuntimeModel model = Create(BackendType.GgmlCuda);
        var unified = (IUnifiedBatchModel)model;
        Finish(model, "k0");
        model.DeviceMemoryProbe = () => (3 * MB, 16 * GB);
        long resident = TensorSharp.GGML.GgmlBasicOps.DeviceCopyCacheResidentBytes();

        model.InjectedSlotCopyRefusals = 2;
        var refused = Assert.Throws<SequenceRoomExhaustedException>(() => unified.EnsureSequenceSlot("huge", 4096));
        Assert.Equal(3 * MB, refused.FreeBytes);
        Assert.True(refused.NeededBytes > refused.FreeBytes, $"needed {refused.NeededBytes}");
        Assert.Contains("4,096 cells", refused.Message);
        Assert.Contains($"{refused.NeededBytes >> 20} MiB of device memory, and the device has 3 MiB free", refused.Message);
        Assert.Equal((1, 1), (model.SlotRefusals, model.RefusedSlotCopies));
        Assert.False(model.HasFusedSequenceCache("huge"));
        Assert.True(TensorSharp.GGML.GgmlBasicOps.DeviceCopyCacheResidentBytes() < resident, "what was idle was not given back first");
        Assert.True(DeviceMemoryRefusal.TryDescribe(new InvalidOperationException("step", refused), out string reason));
        Assert.Equal(refused.Message, reason);

        model.DeviceMemoryProbe = () => (64 * GB, 64 * GB);
        Prompt(model, "next");
        Assert.Equal(expected, Continue(model, "next"));
        Assert.Equal(new[] { "k0" }, model.RetainedPayloadKeys);   // its rows went to the host, not away

        // A conversation the host has no room for either is not released where the request would not fit even then.
        Assert.True(model.RetainSequenceCacheAs("next", "k1"));
        StandardDecoderModel.HostMemoryAvailableForTests.Value = 64 * MB;
        model.DeviceMemoryProbe = () => (3 * MB, 16 * GB);
        model.InjectedSlotCopyRefusals = 2;
        refused = Assert.Throws<SequenceRoomExhaustedException>(() => unified.EnsureSequenceSlot("huge", 16384));
        Assert.Contains("with every finished conversation released", refused.Message);
        Assert.Equal(new[] { "k0", "k1" }, model.RetainedPayloadKeys.OrderBy(k => k, StringComparer.Ordinal));
        Assert.True(model.RetainedDeviceBytesForTests("k1") > 0);
    }

    /// <summary>Copies the device refused are made again once everything idle was given back; beside a running request that leaves
    /// no room the new one waits; and a refusal on a device that reads room enough is left to the first graph, which binds them.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void RefusedCopiesAreMadeAgainOrTheRequestWaits()
    {
        List<int[]> expected = Reference(BackendType.GgmlCuda);
        using Qwen35RuntimeModel model = Create(BackendType.GgmlCuda);
        var unified = (IUnifiedBatchModel)model;

        model.DeviceMemoryProbe = () => (3 * MB, 16 * GB);
        model.InjectedSlotCopyRefusals = 1;
        Prompt(model, "again");
        Assert.Equal((0, 1), (model.SlotRefusals, model.RefusedSlotCopies));
        Assert.Equal(expected, Continue(model, "again"));

        // Admitted by the reading, refused by the device: "again" still runs, so the new request waits for it.
        model.DeviceMemoryProbe = () => (model.RefusedSlotCopies > 1 ? 1 : 64 * GB, 64 * GB);
        model.InjectedSlotCopyRefusals = 2;
        Assert.Throws<SequenceSlotUnavailableException>(() => unified.EnsureSequenceSlot("waits", 4096));
        Assert.False(model.HasFusedSequenceCache("waits"));
        Assert.Equal(0, model.SlotRefusals);

        model.OnSequenceReleased("again");
        model.DeviceMemoryProbe = () => (64 * GB, 64 * GB);
        model.InjectedSlotCopyRefusals = 2;
        Prompt(model, "uploads", reserve: 4096);
        Assert.Equal(expected, Continue(model, "uploads"));
        Assert.Equal(0, model.SlotRefusals);
    }

    /// <summary>Behind an engine, the refused request ends with the typed error - what the server answers 507 with - and the next
    /// one is served.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public async Task BehindAnEngineTheRefusalReachesTheCallerAndTheNextRequestIsServed()
    {
        using Qwen35RuntimeModel model = Create(BackendType.GgmlCuda);
        var config = new SchedulerConfig
        {
            MaxNumBatchedTokens = 256, MaxNumRunningSequences = 4, NumBlocks = 64, BlockSize = 16, EnablePrefixCaching = true,
            StopRepetition = false,
        };
        using var engine = new InferenceEngine(model, config, NullLogger.Instance);
        SequenceState Request(string id) => new(id, _prompt, 4, 16, SamplingConfig.Greedy, cacheScope: id);

        model.DeviceMemoryProbe = () => (1, 16 * GB);
        model.InjectedSlotCopyRefusals = 2;
        var handle = engine.SubmitRequest(Request("refused"));
        var error = await Assert.ThrowsAsync<SequenceRoomExhaustedException>(async () =>
        {
            await foreach (int _ in handle.Tokens.ReadAllAsync()) { }
        });
        Assert.Equal(1, error.FreeBytes);
        await engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromMinutes(1));

        model.DeviceMemoryProbe = () => (64 * GB, 64 * GB);
        var next = engine.SubmitRequest(Request("next"));
        InferenceCompletion done = await next.Completion.WaitAsync(TimeSpan.FromMinutes(2));
        Assert.Equal(4, done.OutputTokenCount);
        Assert.Empty(PrefixTreeInvariantChecker.CheckOnce(engine.RadixCache!.Tree));
    }

    // ---------------------------------------------------------------- growth

    /// <summary>A lone request's slot that the device cannot hold twice - the grown caches beside those the rows are copied from -
    /// grows through the host and continues bit for bit as one that never grew; it failed the conversation's turn. Beside another
    /// request it waits, as before.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void ALoneSlotGrowsThroughTheHostWhereTheDeviceCannotHoldBothCaches()
    {
        List<int[]> expected = Reference(BackendType.GgmlCuda, reserve: 2048);
        using Qwen35RuntimeModel model = Create(BackendType.GgmlCuda);
        model.PooledSlotMoveDisabledForTests = true;
        var unified = (IUnifiedBatchModel)model;
        Finish(model, "k0");
        Prompt(model, "run");
        Assert.True(model.TryRebindRetainedCache("k0", "next"));
        model.InjectedSlotGrowthAllocationFailures = 2;
        Assert.Throws<SequenceSlotUnavailableException>(() => unified.EnsureSequenceSlot("next", 2048));
        Assert.Equal(0, model.SlotGrowthsThroughHost);

        model.OnSequenceReleased("run");
        model.InjectedSlotGrowthAllocationFailures = 2;
        Assert.Equal(_prompt.Length, unified.EnsureSequenceSlot("next", 2048));
        Assert.Equal(1, model.SlotGrowthsThroughHost);
        Assert.Equal(2048, model.SlotCapacityForTests("next"));
        Assert.Equal(expected, Continue(model, "next"));

        // Where the host has no room for the rows either, the growth is what the request is refused for.
        StandardDecoderModel.HostMemoryAvailableForTests.Value = 64 * MB;
        model.InjectedSlotGrowthAllocationFailures = 2;
        var refused = Assert.ThrowsAny<SequenceRoomExhaustedException>(() => unified.EnsureSequenceSlot("next", 4096));
        Assert.True(refused.NeededBytes > 0 && refused.FreeBytes > 0, refused.Message);
    }
}
