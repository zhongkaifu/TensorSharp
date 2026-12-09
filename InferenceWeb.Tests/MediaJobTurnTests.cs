// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// The cancellation and retirement every media job shares (MediaJobTurn, MediaJobs): a picture on the image queue and a clip
// under the video lock both hold a use of their model and its compute lock while they run, so an unload waits for them and
// a job that comes after it is refused; a cancelled one stops at its next step through the token it hands the model, and
// its driver goes on with the next. No weights: stand-in models that step as the runtime does (the token checked before
// every step) and a fake video family for MiniMax-H3's runtime pipeline.
using System.Collections.Concurrent;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Text.Json;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.Cli;
using TensorSharp.Models.MiniMaxH3;
using TensorSharp.Models.QwenImage;
using TensorSharp.Models.SharedDiffusion;
using TensorSharp.Models.Video;
using TensorSharp.Models.WanVideo;
using TensorSharp.Runtime.Scheduling.Diffusion;
using TensorSharp.Server.Hosting;

namespace InferenceWeb.Tests;

public sealed class MediaJobTurnTests : IDisposable
{
    private static readonly TimeSpan TestTimeout = WebUiVideoLoraTests.TestTimeout;

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-media-turn-" + Guid.NewGuid().ToString("N"));
    private readonly VideoExportScope _export = new();
    private readonly Dictionary<string, ModelBase> _byFile = new(StringComparer.Ordinal);
    private readonly List<SteppingImageModel> _pictures = new();
    private readonly List<SteppingVideoModel> _clips = new();
    private readonly ModelService _models;
    private readonly WebUiChatService _chat;

    public MediaJobTurnTests()
    {
        Directory.CreateDirectory(Path.Combine(_dir, "uploads"));
        _models = new ModelService(NullLogger<ModelService>.Instance, (path, _, _, _) => _byFile[Path.GetFileName(path)]);
        _chat = new WebUiChatService(_models, new SessionManager(), WebUiVideoLoraTests.Options(_dir),
            new UploadStoragePolicy(Path.Combine(_dir, "uploads")),
            new SkillRegistry(new SkillRegistryOptions { Roots = Array.Empty<string>() }),
            codeRunner: null, workspaces: null, codeArtifacts: null, NullLoggerFactory.Instance);
    }

    public void Dispose()
    {
        // A failed assertion must not leave a job parked inside the process-wide image queue or video lock.
        foreach (var picture in _pictures) picture.Release.Set();
        foreach (var clip in _clips) clip.Release.Set();
        _models.Dispose();
        _export.Dispose();
        try { Directory.Delete(_dir, recursive: true); } catch { /* best effort */ }
    }

    // ---- the turn itself ---------------------------------------------------------------------------------------------

    [Fact]
    [System.Diagnostics.CodeAnalysis.SuppressMessage("Usage", "xUnit1031", Justification = "The turn holds a thread-affine Monitor and must be disposed on the owning thread.")]
    public void ATurnHoldsAUseAndTheComputeLockUntilItIsDisposed()
    {
        var model = Register("plain.gguf", path => new SteppingImageModel(path));
        using (MediaJobTurn turn = MediaJobTurn.Enter(model, MediaJobKind.Image, () => true, CancellationToken.None))
        {
            Assert.Same(model, turn.Model);
            Assert.True(Monitor.IsEntered(model.GpuComputeLock));
            Assert.False(model.WaitForUsesToDrain(TimeSpan.Zero));
            Assert.False(Task.Run(() => TryTake(model.GpuComputeLock)).Result);
            turn.Checkpoint();
            turn.ThrowIfRetiring();
        }
        Assert.False(Monitor.IsEntered(model.GpuComputeLock));
        Assert.True(model.WaitForUsesToDrain(TimeSpan.Zero));
        model.Dispose();
    }

    /// <summary>
    /// The refusals in the video path's order (a cancellation, a model switched while the job waited, a model being
    /// unloaded, one that began unloading while the job waited for the compute lock), each reported with its code, and none
    /// leaving a use or the lock behind.
    /// </summary>
    [Fact]
    public void ARefusedOrCancelledTurnLeavesNothingHeld()
    {
        var model = Register("plain.gguf", path => new SteppingImageModel(path));
        var codes = new List<string>();
        int cancelled = 0;
        MediaJobTurn Enter(Func<bool> loaded, CancellationToken ct) =>
            MediaJobTurn.Enter(model, MediaJobKind.Image, loaded, ct, codes.Add, () => cancelled++);

        Assert.ThrowsAny<OperationCanceledException>(() => Enter(() => false, new CancellationToken(canceled: true)));
        Assert.Equal(1, cancelled);

        var changed = Assert.Throws<MediaModelUnavailableException>(() => Enter(() => false, CancellationToken.None));
        Assert.Equal("The selected image model changed while generation was queued.", changed.Message);

        model.BeginRetirement();
        var unloading = Assert.Throws<MediaModelUnavailableException>(() => Enter(() => true, CancellationToken.None));
        Assert.Equal("The image model is being unloaded; retry after loading it.", unloading.Message);
        Assert.IsAssignableFrom<InvalidOperationException>(unloading);

        Assert.Equal(new[] { MediaJobTurn.RefusedModelChanged, MediaJobTurn.RefusedModelUnloading }, codes);
        Assert.True(model.WaitForUsesToDrain(TimeSpan.Zero));
        Assert.True(TryTake(model.GpuComputeLock));
        model.Dispose();
    }

    [Fact]
    public async Task AModelThatBeginsUnloadingWhileTheTurnWaitsForTheComputeLockRefusesIt()
    {
        var model = Register("plain.gguf", path => new SteppingImageModel(path));
        var codes = new List<string>();
        Task<Exception> waiting;
        lock (model.GpuComputeLock)
        {
            waiting = Task.Run(() => Record.Exception(() =>
                MediaJobTurn.Enter(model, MediaJobKind.Video, () => true, CancellationToken.None, codes.Add).Dispose()));
            // The turn holds a use and waits for the lock.
            Assert.True(SpinWait.SpinUntil(() => !model.WaitForUsesToDrain(TimeSpan.Zero), TestTimeout));
            model.BeginRetirement();
        }
        var refused = Assert.IsType<MediaModelUnavailableException>(await waiting.WaitAsync(TestTimeout));
        Assert.Equal("The selected video model is being unloaded.", refused.Message);
        Assert.Equal(new[] { MediaJobTurn.RefusedModelUnloading }, codes);
        Assert.True(model.WaitForUsesToDrain(TimeSpan.Zero));
        Assert.True(TryTake(model.GpuComputeLock));
        model.Dispose();
    }

    [Fact]
    public void AMediaJobCountsFromAcceptanceUntilItsTicketIsDisposedOnce()
    {
        var jobs = new MediaJobs();
        MediaJobs.Ticket first = jobs.Accept(), second = jobs.Accept();
        Assert.Equal(2, jobs.Active);
        first.Dispose();
        first.Dispose();
        Assert.Equal(1, jobs.Active);
        second.Dispose();
        Assert.Equal(0, jobs.Active);
    }

    // ---- pictures on the server's image queue --------------------------------------------------------------------------

    /// <summary>
    /// A picture cancelled while it runs stops before its next step from the token its job hands the model (the step
    /// callback did not throw: the cancel came between steps), the request ends as cancelled, and the picture queued behind
    /// it runs next, whole. Both held the model's compute lock and a use while they ran, and left neither.
    /// </summary>
    [Fact]
    public async Task ACancelledPictureStopsAtItsNextStepAndTheQueuedOneRunsNext()
    {
        var model = LoadPictures();
        model.HoldAt("first", 2);
        using var cancel = new CancellationTokenSource();
        Task<object> first = _chat.ImageGenerateAsync(Body("first"), cancel.Token);
        Assert.True(model.Held.Wait(TestTimeout));
        Task<object> second = _chat.ImageGenerateAsync(Body("second"), CancellationToken.None);
        Assert.True(_chat.IsGeneratingMedia);

        cancel.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => first.WaitAsync(TestTimeout));
        JsonElement done = JsonSerializer.SerializeToElement(await second.WaitAsync(TestTimeout));
        Assert.True(done.GetProperty("ok").GetBoolean());

        Assert.Equal(new[] { 1, 2 }, model.StepsOf("first"));
        Assert.Equal(new[] { 1, 2, 3, 4 }, model.StepsOf("second"));
        Assert.True(model.CancelledThroughItsToken("first"));
        Assert.All(model.Calls, c => Assert.True(c.HeldComputeLock && c.TokenCanCancel));
        Assert.False(_chat.IsGeneratingMedia);
        Assert.True(model.WaitForUsesToDrain(TimeSpan.Zero));
        Assert.True(TryTake(model.GpuComputeLock));
    }

    /// <summary>The streamed route: a consumer that goes away stops the picture at its next step the same way, and the
    /// picture after it runs.</summary>
    [Fact]
    public async Task AStreamedPictureWhoseClientLeavesStopsAtItsNextStep()
    {
        var model = LoadPictures();
        model.HoldAt("first", 2);
        using var cancel = new CancellationTokenSource();
        await using (var frames = _chat.ImageGenerateStreamAsync(Body("first"), cancel.Token).GetAsyncEnumerator(CancellationToken.None))
        {
            ValueTask<bool> next = frames.MoveNextAsync();
            Assert.True(model.Held.Wait(TestTimeout));
            cancel.Cancel();
            // The steps' frames, then the end of the stream: a cancellation, no error frame.
            var seen = new List<JsonElement>();
            for (bool more = await next.AsTask().WaitAsync(TestTimeout); more; more = await frames.MoveNextAsync().AsTask().WaitAsync(TestTimeout))
                seen.Add(JsonSerializer.SerializeToElement(frames.Current));
            Assert.DoesNotContain(seen, f => f.TryGetProperty("done", out _));
        }
        Assert.Equal(new[] { 1, 2 }, model.StepsOf("first"));
        Assert.True(model.CancelledThroughItsToken("first"));

        JsonElement done = JsonSerializer.SerializeToElement(await _chat.ImageGenerateAsync(Body("second"), CancellationToken.None).WaitAsync(TestTimeout));
        Assert.True(done.GetProperty("ok").GetBoolean());
        Assert.False(_chat.IsGeneratingMedia);
    }

    /// <summary>
    /// An unload issued while a picture runs waits for it, as for a clip: the model is unpublished and retiring at once, the
    /// picture finishes every step, and only then is the model disposed, once, never under the picture.
    /// </summary>
    [Fact]
    public async Task AnUnloadDuringAPictureWaitsForItAndDisposesTheModelAfter()
    {
        var model = LoadPictures();
        model.HoldAt("first", 2);
        Task<object> first = _chat.ImageGenerateAsync(Body("first"), CancellationToken.None);
        Assert.True(model.Held.Wait(TestTimeout));

        var unload = Task.Run(() => _models.UnloadModel());
        Assert.True(SpinWait.SpinUntil(() => model.IsRetiring, TestTimeout));
        Assert.Null(_models.Model);
        await Task.Delay(300);
        Assert.False(unload.IsCompleted);
        Assert.Equal(0, model.DisposeCalls);

        model.Release.Set();
        JsonElement done = JsonSerializer.SerializeToElement(await first.WaitAsync(TestTimeout));
        Assert.True(done.GetProperty("ok").GetBoolean());
        await unload.WaitAsync(TestTimeout);
        Assert.Equal(new[] { 1, 2, 3, 4 }, model.StepsOf("first"));
        Assert.Equal(1, model.DisposeCalls);
        Assert.False(model.DisposedWhileBusy);
        Assert.False(_chat.IsGeneratingMedia);
    }

    /// <summary>A picture for a model already being unloaded is refused (503, the video routes' reason in the image
    /// routes' words) on the plain and the streamed route, and never reaches the model.</summary>
    [Fact]
    public async Task APictureForAModelBeingUnloadedIsRefusedAndNeverReachesIt()
    {
        const string Unloading = "The image model is being unloaded; retry after loading it.";
        var model = LoadPictures();
        model.BeginRetirement();

        var refused = await Assert.ThrowsAsync<WebUiRequestRejectedException>(() =>
            _chat.ImageGenerateAsync(Body("late"), CancellationToken.None).WaitAsync(TestTimeout));
        Assert.Equal(503, refused.StatusCode);
        Assert.Equal(Unloading, refused.Message);

        var frames = new List<JsonElement>();
        await foreach (object frame in _chat.ImageGenerateStreamAsync(Body("late"), CancellationToken.None))
            frames.Add(JsonSerializer.SerializeToElement(frame));
        JsonElement last = Assert.Single(frames);
        Assert.True(last.GetProperty("done").GetBoolean());
        Assert.Equal(Unloading, last.GetProperty("error").GetString());

        Assert.Empty(model.Calls);
        Assert.False(_chat.IsGeneratingMedia);
        Assert.True(model.WaitForUsesToDrain(TimeSpan.Zero));
        Assert.True(TryTake(model.GpuComputeLock));
    }

    /// <summary>A picture that waited in the queue behind one an unload then waited for finds its model gone and is
    /// refused rather than run on a model being disposed.</summary>
    [Fact]
    public async Task APictureQueuedBehindAnUnloadIsRefused()
    {
        var model = LoadPictures();
        model.HoldAt("first", 2);
        Task<object> first = _chat.ImageGenerateAsync(Body("first"), CancellationToken.None);
        Assert.True(model.Held.Wait(TestTimeout));
        Task<object> queued = _chat.ImageGenerateAsync(Body("queued"), CancellationToken.None);
        Assert.True(SpinWait.SpinUntil(() => ImageQueue.Pending > 0, TestTimeout));

        var unload = Task.Run(() => _models.UnloadModel());
        Assert.True(SpinWait.SpinUntil(() => model.IsRetiring, TestTimeout));
        model.Release.Set();

        Assert.True(JsonSerializer.SerializeToElement(await first.WaitAsync(TestTimeout)).GetProperty("ok").GetBoolean());
        var refused = await Assert.ThrowsAsync<WebUiRequestRejectedException>(() => queued.WaitAsync(TestTimeout));
        Assert.Equal(503, refused.StatusCode);
        Assert.Equal("The selected image model changed while generation was queued.", refused.Message);
        await unload.WaitAsync(TestTimeout);

        Assert.Equal(new[] { "first" }, model.Calls.Select(c => c.Prompt));
        Assert.Equal(1, model.DisposeCalls);
        Assert.False(model.DisposedWhileBusy);
        Assert.False(_chat.IsGeneratingMedia);
    }

    // ---- clips ----------------------------------------------------------------------------------------------------------

    /// <summary>
    /// The streamed clip's request token reaches the model (as LTX and MiniMax-H3 hand it to the runtime): a client that
    /// goes away between steps stops the clip before the next, and the clip after it runs. The video path's own driver (one
    /// clip at a time) and its refusals are WebUiVideoLoraTests'.
    /// </summary>
    [Fact]
    public async Task AStreamedClipWhoseClientLeavesStopsAtItsNextStepThroughItsToken()
    {
        var model = Load("clips.gguf", path => new SteppingVideoModel(path));
        _clips.Add(model);
        model.HoldAt("first", 2);
        using var cancel = new CancellationTokenSource();
        await using (var frames = _chat.VideoGenerateStreamAsync(VideoBody("first"), null, cancel.Token).GetAsyncEnumerator(CancellationToken.None))
        {
            ValueTask<bool> next = frames.MoveNextAsync();
            Assert.True(model.Held.Wait(TestTimeout));
            cancel.Cancel();
            for (bool more = await next.AsTask().WaitAsync(TestTimeout); more; more = await frames.MoveNextAsync().AsTask().WaitAsync(TestTimeout)) { }
        }
        Assert.Equal(new[] { 1, 2 }, model.StepsOf("first"));
        Assert.True(model.CancelledThroughItsToken("first"));

        var frames2 = new List<JsonElement>();
        await foreach (object frame in _chat.VideoGenerateStreamAsync(VideoBody("second"), null, CancellationToken.None))
            frames2.Add(JsonSerializer.SerializeToElement(frame));
        Assert.Equal(SteppingVideoModel.Reached, frames2[^1].GetProperty("error").GetString());
        Assert.Equal(new[] { 1, 2, 3 }, model.StepsOf("second"));
        Assert.All(model.Calls, c => Assert.True(c.HeldComputeLock));
        Assert.False(_chat.IsGeneratingMedia);
        Assert.True(model.WaitForUsesToDrain(TimeSpan.Zero));
    }

    /// <summary>
    /// MiniMax-H3 video (no constructor ran; its runtime pipeline over a fake family): a token cancelled during step 1 stops
    /// the clip before step 2 from the token alone, the pipeline's workspaces are released and its weights stay resident.
    /// </summary>
    [Fact]
    public void AMiniMaxH3ClipCancelledDuringAStepStopsBeforeTheNextAndReleasesTheWorkspaces()
    {
        var family = new FakeVideoFamily();
        var model = (MiniMaxH3Model)RuntimeHelpers.GetUninitializedObject(typeof(MiniMaxH3Model));
        SetField(model, "_generationLock", new object());
        SetField(model, $"<{nameof(MiniMaxH3Model.Partition)}>k__BackingField", MiniMaxH3Partition.FirstLastFrame);
        SetField(model, "_firstLastDitPath", "fake-denoiser.gguf");
        var pipeline = new DiffusionVideoPipeline(family, new DiffusionLoad { Backend = BackendType.Cpu },
            new ResidencyPlanner(() => null, _ => { }), _ => { });
        SetField(model, "_pipeline", pipeline);

        using var cancel = new CancellationTokenSource();
        var steps = new List<int>();
        var p = new VideoGenerationParams
        {
            Seed = 1,
            CancellationToken = cancel.Token,
            // Only cancels: before the token reached MiniMax-H3's pipeline, the step callback had to throw.
            OnStep = (step, _) => { steps.Add(step); if (step == 1) cancel.Cancel(); },
        };
        Assert.ThrowsAny<OperationCanceledException>(() => model.GenerateVideo("a kite", p));
        Assert.Equal(new[] { 1 }, steps);
        Assert.Equal(new[] { "step 0" }, family.Events.Where(e => e.StartsWith("step")).ToArray());
        Assert.DoesNotContain("decode", family.Events);
        Assert.Contains("release denoiser workspace", family.Events);
        Assert.Contains("release conditioner workspace", family.Events);
        Assert.DoesNotContain("release denoiser", family.Events);
        Assert.True(pipeline.IsResident(DiffusionComponent.Denoiser));
    }

    // ---- the CLI's Ctrl+C -----------------------------------------------------------------------------------------------

    [Fact]
    public void TheCliIsFirstCtrlCCancelsTheRunAndASecondOneIsLeftToEndTheProcess()
    {
        using var interrupt = new CliMediaInterrupt(listen: false);
        Assert.False(interrupt.Interrupted);
        Assert.True(interrupt.Interrupt());
        Assert.True(interrupt.Token.IsCancellationRequested);
        Assert.True(interrupt.Interrupted);
        Assert.False(interrupt.Interrupt());
        Assert.Equal(130, HostExitCodes.Interrupted);
    }

    // ---- helpers ---------------------------------------------------------------------------------------------------------

    private static DiffusionJobQueue ImageQueue =>
        (DiffusionJobQueue)typeof(WebUiChatService).GetField("_imageQueue", BindingFlags.Static | BindingFlags.NonPublic)!.GetValue(null)!;

    private static JsonElement Body(string prompt) => JsonSerializer.SerializeToElement(new { prompt, width = 32, height = 32 });

    private static JsonElement VideoBody(string prompt) => JsonSerializer.SerializeToElement(new { prompt });

    private T Register<T>(string name, Func<string, T> create) where T : ModelBase
    {
        var model = create(WebUiVideoLoraTests.WriteStandInGguf(_dir, name));
        _byFile[name] = model;
        return model;
    }

    private T Load<T>(string name, Func<string, T> create) where T : ModelBase
    {
        var model = Register(name, create);
        _models.LoadModel(Path.Combine(_dir, name), null, "cpu");
        Assert.Same(model, _models.Model);
        return model;
    }

    private SteppingImageModel LoadPictures()
    {
        var model = Load("pictures.gguf", path => new SteppingImageModel(path));
        _pictures.Add(model);
        return model;
    }

    private static bool TryTake(object gate)
    {
        if (!Monitor.TryEnter(gate)) return false;
        Monitor.Exit(gate);
        return true;
    }

    private static void SetField(MiniMaxH3Model model, string field, object value) =>
        (typeof(MiniMaxH3Model).GetField(field, BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new MissingFieldException(nameof(MiniMaxH3Model), field)).SetValue(model, value);

    // ---- stand-ins ------------------------------------------------------------------------------------------------------

    /// <summary>What a stand-in saw of one call.</summary>
    internal sealed record Call(string Prompt, bool HeldComputeLock, bool TokenCanCancel)
    {
        public readonly List<int> Steps = new();
        public bool CancelledThroughToken;
    }

    /// <summary>
    /// The part of a stand-in that steps as the diffusion runtime does: the request's token checked before every step, the
    /// step reported, and, at <see cref="HoldAt"/>'s step of its prompt, a wait for <see cref="Release"/> or the token
    /// (so a cancel arrives between steps, where only the token can see it). It takes no lock of its own around a call and
    /// Dispose, so only the chat service's turn keeps an unload out, and it records one that got in.
    /// </summary>
    internal sealed class Stepper
    {
        private readonly ConcurrentQueue<Call> _calls = new();
        private string _holdPrompt;
        private int _holdStep;
        private int _busy;

        internal readonly ManualResetEventSlim Held = new(), Release = new();
        internal int DisposeCalls;
        internal bool DisposedWhileBusy;
        internal IReadOnlyList<Call> Calls => _calls.ToArray();

        internal void HoldAt(string prompt, int step) => (_holdPrompt, _holdStep) = (prompt, step);

        internal int[] StepsOf(string prompt) => Calls.Single(c => c.Prompt == prompt).Steps.ToArray();

        internal void Run(ModelBase model, string prompt, int total, CancellationToken token, Action<int> report)
        {
            var call = new Call(prompt, Monitor.IsEntered(model.GpuComputeLock), token.CanBeCanceled);
            _calls.Enqueue(call);
            Interlocked.Increment(ref _busy);
            try
            {
                for (int step = 1; step <= total; step++)
                {
                    if (token.IsCancellationRequested) call.CancelledThroughToken = true;
                    token.ThrowIfCancellationRequested();
                    call.Steps.Add(step);
                    report(step);
                    if (prompt == _holdPrompt && step == _holdStep)
                    {
                        Held.Set();
                        WaitHandle.WaitAny(new[] { Release.WaitHandle, token.WaitHandle }, TestTimeout);
                    }
                }
            }
            finally
            {
                Interlocked.Decrement(ref _busy);
            }
        }

        internal void Disposing()
        {
            DisposeCalls++;
            if (Volatile.Read(ref _busy) > 0) DisposedWhileBusy = true;
        }
    }

    /// <summary>A picture model of four steps with no weights; see <see cref="Stepper"/>.</summary>
    internal sealed class SteppingImageModel : ModelBase, IImageGenerationModel
    {
        private readonly Stepper _stepper = new();

        internal SteppingImageModel(string path) : base(path, BackendType.Cpu) =>
            Config = new ModelConfig { Architecture = "stepping-image" };

        internal ManualResetEventSlim Held => _stepper.Held;
        internal ManualResetEventSlim Release => _stepper.Release;
        internal int DisposeCalls => _stepper.DisposeCalls;
        internal bool DisposedWhileBusy => _stepper.DisposedWhileBusy;
        internal IReadOnlyList<Call> Calls => _stepper.Calls;
        internal void HoldAt(string prompt, int step) => _stepper.HoldAt(prompt, step);
        internal int[] StepsOf(string prompt) => _stepper.StepsOf(prompt);
        internal bool CancelledThroughItsToken(string prompt) => Calls.Single(c => c.Prompt == prompt).CancelledThroughToken;

        public string ImageModelFamily => "stepping-image";
        public bool SupportsImageEdit => true;

        public RgbImage GenerateImage(string prompt, QwenImageParams p = null) => Make(prompt, p ?? new QwenImageParams());
        public RgbImage EditImage(string prompt, IReadOnlyList<RgbImage> inputs, QwenImageParams p) => Make(prompt, p);

        private RgbImage Make(string prompt, QwenImageParams p)
        {
            _stepper.Run(this, prompt, 4, p.CancellationToken, step => p.OnStep?.Invoke(step, 4, null));
            return new RgbImage(8, 8, new float[8 * 8 * 3]);
        }

        public override void Dispose()
        {
            _stepper.Disposing();
            base.Dispose();
        }

        protected override float[] ForwardCore(int[] tokens) => Array.Empty<float>();
        protected override void ResetKVCacheCore() { }
    }

    /// <summary>A clip model of three steps with no weights that ends every clip it finishes with <see cref="Reached"/>
    /// (no frames to save); see <see cref="Stepper"/>.</summary>
    internal sealed class SteppingVideoModel : ModelBase, IVideoGenerationModel
    {
        internal const string Reached = "The clip ran every step.";
        private readonly Stepper _stepper = new();

        internal SteppingVideoModel(string path) : base(path, BackendType.Cpu) => Config = new ModelConfig { Architecture = "wan" };

        internal ManualResetEventSlim Held => _stepper.Held;
        internal ManualResetEventSlim Release => _stepper.Release;
        internal IReadOnlyList<Call> Calls => _stepper.Calls;
        internal void HoldAt(string prompt, int step) => _stepper.HoldAt(prompt, step);
        internal int[] StepsOf(string prompt) => _stepper.StepsOf(prompt);
        internal bool CancelledThroughItsToken(string prompt) => Calls.Single(c => c.Prompt == prompt).CancelledThroughToken;

        public string VideoModelFamily => "wan";
        public bool SupportsAudio => false;
        public bool SupportsImageConditioning => false;
        public bool SupportsEndImageConditioning => false;
        public bool SupportsReferenceConditioning => false;

        public GeneratedVideo GenerateVideo(string prompt, VideoGenerationParams p = null)
        {
            p ??= new VideoGenerationParams();
            _stepper.Run(this, prompt, 3, p.CancellationToken, step => p.OnStep?.Invoke(step, 3));
            throw new NotSupportedException(Reached);
        }

        public override void Dispose()
        {
            _stepper.Disposing();
            base.Dispose();
        }

        protected override float[] ForwardCore(int[] tokens) => throw new NotSupportedException();
        protected override void ResetKVCacheCore() { }
    }

    /// <summary>A one-pass video family of three Euler steps on a 4-value stream, recording what its components do.</summary>
    private sealed class FakeVideoFamily : IVideoDiffusionFamily
    {
        private static readonly float[] Sigmas = { 1f, 0.7f, 0.3f, 0f };

        public List<string> Events { get; } = new();
        public string Id => "fake-video";
        public string DisplayName => "Fake video";

        public IConditioner CreateConditioner(DiffusionLoad load) => new Component(this, "conditioner");
        public IDenoiser CreateDenoiser(DiffusionLoad load, string file) => new Component(this, "denoiser");
        public IResidentComponent CreateVideoCodec(DiffusionLoad load) => new Component(this, "vae");
        public IResidentComponent CreateAudioCodec(DiffusionLoad load) => null;

        public DiffusionVideoJob Prepare(DiffusionVideoRequest request, DiffusionVideoComponents components) => new()
        {
            Recipe = new SamplingRecipe { Schedule = DiffusionSchedule.Explicit, Steps = 3, Sigmas = Sigmas },
            Steps = 3,
            Sigmas = Sigmas,
            DenoiserFile = "fake-denoiser.gguf",
            GeometryClass = "8x8x1",
            Demands = new List<PhaseDemand>
            {
                new(DiffusionPhase.Condition, DiffusionComponent.Conditioner, 1),
                new(DiffusionPhase.Denoise, DiffusionComponent.Denoiser, 1),
                new(DiffusionPhase.Decode, DiffusionComponent.Vae, 1),
            },
        };

        public ConditioningSet Condition(DiffusionVideoJob job, IConditioner conditioner, CancellationToken cancellationToken)
        {
            Events.Add("condition");
            return new ConditioningSet(new float[2], 1, 2);
        }

        public void EncodeVideo(DiffusionVideoJob job, IResidentComponent videoCodec, Action<DiffusionVideoProgress> report,
            CancellationToken cancellationToken) { }

        public void EncodeAudio(DiffusionVideoJob job, IResidentComponent audioCodec, CancellationToken cancellationToken) { }

        public DiffusionStreams InitialStreams(DiffusionVideoJob job) =>
            new(new Dictionary<string, float[]> { [DiffusionStreams.Primary] = new float[] { 1, 2, 3, 4 } });

        public DenoiseStepInputs StepInputs(DiffusionVideoJob job, ConditioningSet conditioning, DiffusionStreams state, StepState step) => new()
        {
            Latent = state[DiffusionStreams.Primary],
            Conditioning = conditioning,
            Layout = new DiffusionLayout { Rows = 5, TargetStart = 1, TargetRows = 4 },
            Step = step,
            Recipe = job.Recipe,
        };

        public DiffusionStreams SamplerVelocities(DiffusionVideoJob job, DiffusionStreams state, DenoiseStepInputs inputs, StepOutput output,
            StepState step) => new(new Dictionary<string, float[]> { [DiffusionStreams.Primary] = output.Velocity });

        public RgbImage[] DecodeVideo(DiffusionVideoJob job, DiffusionStreams state, IResidentComponent videoCodec,
            Action<DiffusionVideoProgress> report, CancellationToken cancellationToken)
        {
            Events.Add("decode");
            return new[] { new RgbImage(8, 8, new float[8 * 8 * 3]) };
        }

        public (float[][] Channels, int SampleRate) DecodeAudio(DiffusionVideoJob job, DiffusionStreams state, IResidentComponent audioCodec,
            CancellationToken cancellationToken) => (null, 0);

        private sealed class Component(FakeVideoFamily family, string name) : IConditioner, IDenoiser
        {
            public long WeightBytes => 1;
            public long WorkingBytes(DiffusionWorkload workload) => 1;
            public void ReleaseDevice() => family.Events.Add($"release {name}");
            public void ReleaseWorkspace() => family.Events.Add($"release {name} workspace");
            public void Dispose() => family.Events.Add($"dispose {name}");
            public DenoiserCaps Caps { get; } = new();

            public ConditioningSet Encode(string prompt, IReadOnlyList<PresentedImage> pictures, CancellationToken cancellationToken) =>
                throw new NotSupportedException();

            public StepOutput Step(DenoiseStepInputs inputs, AdapterSet adapters, CancellationToken cancellationToken)
            {
                family.Events.Add($"step {inputs.Step.Index}");
                return new StepOutput(inputs.Latent.Select(v => v * 0.5f).ToArray());
            }
        }
    }
}
