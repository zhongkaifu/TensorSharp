// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Models.Architecture;
using TensorSharp.Runtime;
using TensorSharp.Server;

namespace InferenceWeb.Tests;

/// <summary>
/// A companion's one-time device setup (a vision tower's blank encode) runs inside the load unless the host defers it:
/// the server's startup load does, and runs it once its port is open, in an idle moment, as a use of the model that an
/// unload neither waits long for nor races.
/// </summary>
public sealed class DeferredMediaWarmUpTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"ts-deferred-warmup-{Guid.NewGuid():N}");

    public DeferredMediaWarmUpTests() => Directory.CreateDirectory(_dir);

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private string WriteMinimalGguf(string name)
    {
        string path = Path.Combine(_dir, name);
        using var bw = new BinaryWriter(File.Create(path));
        bw.Write(0x46554747u); // "GGUF"
        bw.Write(3u);          // version
        bw.Write(0UL);         // tensor count
        bw.Write(0UL);         // metadata count
        bw.Write(new byte[8]);
        return path;
    }

    /// <summary>A model whose vision "tower" is a counter: loading it registers a warm-up, as the families do.</summary>
    private sealed class TowerModel : ModelBase, IVisionCapableModel
    {
        public TowerModel(string ggufPath)
            : base(ggufPath, BackendType.Cpu)
        {
            Config = new ModelConfig { Architecture = "deferred-warmup-test" };
        }

        public int Towers;
        public int WarmUps;
        public Action OnWarmUp;

        public bool IsVisionEncoderLoaded => Towers > 0;

        public void LoadVisionEncoder(string mmProjPath)
        {
            int tower = ++Towers;
            // As the families register theirs: a warm-up of a tower that was replaced meanwhile does nothing.
            AddMediaWarmUp(() =>
            {
                if (tower != Towers) return;
                OnWarmUp?.Invoke();
                WarmUps++;
            });
        }

        public void SetVisionEmbeddings(Tensor embeddings, int insertPosition) { }

        protected override float[] ForwardCore(int[] tokens) => Array.Empty<float>();

        protected override void ResetKVCacheCore() { }
    }

    [Fact]
    public void AWarmUpRunsInsideTheLoadUnlessTheHostDefersIt()
    {
        using var model = new TowerModel(WriteMinimalGguf("m.gguf"));

        model.MultimodalInjector.LoadProjectors(WriteMinimalGguf("p.gguf"));
        Assert.Equal(1, model.WarmUps);
        Assert.Equal(0, model.PendingMediaWarmUps);

        model.DefersMediaWarmUps = true;
        model.MultimodalInjector.LoadProjectors(WriteMinimalGguf("p.gguf"));
        Assert.Equal(1, model.WarmUps);
        Assert.Equal(1, model.PendingMediaWarmUps);

        Assert.Equal(1, model.RunMediaWarmUps());
        Assert.Equal(2, model.WarmUps);
        Assert.Equal(0, model.PendingMediaWarmUps);
        // Each once.
        Assert.Equal(0, model.RunMediaWarmUps());
        Assert.Equal(2, model.WarmUps);
    }

    [Fact]
    public void ATowerReplacedBeforeItsWarmUpRanIsNotWarmed()
    {
        using var model = new TowerModel(WriteMinimalGguf("m.gguf")) { DefersMediaWarmUps = true };
        string projector = WriteMinimalGguf("p.gguf");
        model.MultimodalInjector.LoadProjectors(projector);
        model.MultimodalInjector.LoadProjectors(projector);

        Assert.Equal(2, model.PendingMediaWarmUps);
        Assert.Equal(2, model.RunMediaWarmUps());
        // Only the tower the model still has.
        Assert.Equal(1, model.WarmUps);
    }

    private ModelService Service(out Func<TowerModel> loaded)
    {
        TowerModel made = null;
        var service = new ModelService(NullLogger<ModelService>.Instance, (path, _, _, _) => made = new TowerModel(path));
        loaded = () => made;
        return service;
    }

    [Fact]
    public void TheStartupLoadLeavesTheWarmUpToTheHostWhichRunsItOnce()
    {
        using ModelService service = Service(out Func<TowerModel> loaded);
        service.DeferStartupMediaWarmUps = true;
        service.LoadStartupModel(WriteMinimalGguf("m.gguf"), WriteMinimalGguf("p.gguf"), "cpu");

        TowerModel model = loaded();
        Assert.Equal(1, model.Towers);
        Assert.Equal(0, model.WarmUps);
        Assert.Equal(1, model.PendingMediaWarmUps);

        Assert.Equal(1, service.RunDeferredMediaWarmUps(settle: TimeSpan.Zero, patience: TimeSpan.FromSeconds(5)));
        Assert.Equal(1, model.WarmUps);
        Assert.Equal(0, service.RunDeferredMediaWarmUps(settle: TimeSpan.Zero, patience: TimeSpan.FromSeconds(5)));
        Assert.Equal(1, model.WarmUps);

        // What this model loads after the host ran its deferred batch warms inside the load again.
        model.MultimodalInjector.LoadProjectors(WriteMinimalGguf("p2.gguf"));
        Assert.Equal(2, model.WarmUps);
        Assert.Equal(0, model.PendingMediaWarmUps);
    }

    [Fact]
    public void AnyOtherLoadWarmsItsCompanionsInsideTheLoad()
    {
        using ModelService service = Service(out Func<TowerModel> loaded);
        service.DeferStartupMediaWarmUps = true;
        // Not the startup load (the Web UI's, a protocol adapter's reload): nobody would run what it deferred.
        service.LoadModel(WriteMinimalGguf("m.gguf"), WriteMinimalGguf("p.gguf"), "cpu");

        Assert.Equal(1, loaded().WarmUps);
        Assert.Equal(0, loaded().PendingMediaWarmUps);
        Assert.Equal(0, service.RunDeferredMediaWarmUps(settle: TimeSpan.Zero, patience: TimeSpan.FromSeconds(1)));
    }

    [Fact]
    public void AModelUnloadedWhileTheWarmUpWaitsIsNotWarmedAndTheUnloadDoesNotWaitForIt()
    {
        using ModelService service = Service(out Func<TowerModel> loaded);
        service.DeferStartupMediaWarmUps = true;
        service.LoadStartupModel(WriteMinimalGguf("m.gguf"), WriteMinimalGguf("p.gguf"), "cpu");
        TowerModel model = loaded();

        // The warm-up thread is still settling (requests go first) when the model is unloaded.
        var warmUp = Task.Run(() => service.RunDeferredMediaWarmUps(settle: TimeSpan.FromSeconds(2), patience: TimeSpan.FromSeconds(10)));
        Thread.Sleep(100);
        var unload = System.Diagnostics.Stopwatch.StartNew();
        service.UnloadModel();
        unload.Stop();

        Assert.True(unload.Elapsed < TimeSpan.FromSeconds(1.5), $"the unload took {unload.Elapsed.TotalSeconds:F1} s");
        Assert.True(warmUp.Wait(TimeSpan.FromSeconds(30)));
        Assert.Equal(0, warmUp.Result);
        Assert.Equal(0, model.WarmUps);
    }

    [Fact]
    public void AnUnloadThatArrivesDuringTheWarmUpWaitsForItToFinish()
    {
        using ModelService service = Service(out Func<TowerModel> loaded);
        service.DeferStartupMediaWarmUps = true;
        service.LoadStartupModel(WriteMinimalGguf("m.gguf"), WriteMinimalGguf("p.gguf"), "cpu");
        TowerModel model = loaded();
        using var inside = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        bool unloadedInside = false;
        model.OnWarmUp = () =>
        {
            inside.Set();
            release.Wait(TimeSpan.FromSeconds(30));
        };

        var warmUp = Task.Run(() => service.RunDeferredMediaWarmUps(settle: TimeSpan.Zero, patience: TimeSpan.FromSeconds(5)));
        Assert.True(inside.Wait(TimeSpan.FromSeconds(30)));
        var unload = Task.Run(() =>
        {
            service.UnloadModel();
            unloadedInside = !release.IsSet;
        });
        // The encoder is running: the model's memory must stay until it leaves.
        Assert.False(unload.Wait(TimeSpan.FromMilliseconds(300)));
        release.Set();

        Assert.True(warmUp.Wait(TimeSpan.FromSeconds(30)));
        Assert.True(unload.Wait(TimeSpan.FromSeconds(30)));
        Assert.Equal(1, warmUp.Result);
        Assert.Equal(1, model.WarmUps);
        Assert.False(unloadedInside);
    }

    [Fact]
    public void AMediaRequestPreparingItsEncodesGoesFirst()
    {
        using ModelService service = Service(out Func<TowerModel> loaded);
        service.DeferStartupMediaWarmUps = true;
        service.LoadStartupModel(WriteMinimalGguf("m.gguf"), WriteMinimalGguf("p.gguf"), "cpu");
        TowerModel model = loaded();
        using var holding = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        // A request's media preparation holds the model's media lock while it encodes (and so sets the tower up itself).
        var request = new Thread(() =>
        {
            lock (model.MediaPreparationLock)
            {
                holding.Set();
                release.Wait(TimeSpan.FromSeconds(30));
            }
        });
        request.Start();
        Assert.True(holding.Wait(TimeSpan.FromSeconds(30)));

        // Its patience runs out while the request still encodes: it then waits for the lock, between steps.
        var warmUp = Task.Run(() => service.RunDeferredMediaWarmUps(settle: TimeSpan.Zero, patience: TimeSpan.FromMilliseconds(200)));
        Assert.False(warmUp.Wait(TimeSpan.FromMilliseconds(800)));
        Assert.Equal(0, model.WarmUps);
        release.Set();

        Assert.True(warmUp.Wait(TimeSpan.FromSeconds(30)));
        Assert.True(request.Join(TimeSpan.FromSeconds(30)));
        Assert.Equal(1, warmUp.Result);
        Assert.Equal(1, model.WarmUps);
    }

    /// <summary>Requests one after another: the warm-up begins a whole quiet stretch after the last of them, not in the first
    /// idle instant between two.</summary>
    [Fact]
    public void TheWarmUpWaitsForAQuietStretchAfterTheLastRequest()
    {
        using ModelService service = Service(out Func<TowerModel> loaded);
        service.DeferStartupMediaWarmUps = true;
        service.LoadStartupModel(WriteMinimalGguf("m.gguf"), WriteMinimalGguf("p.gguf"), "cpu");
        TowerModel model = loaded();
        var clock = System.Diagnostics.Stopwatch.StartNew();
        TimeSpan ranAt = default, lastRequest = default, settle = TimeSpan.FromMilliseconds(700);
        model.OnWarmUp = () => ranAt = clock.Elapsed;
        using var holding = new ManualResetEventSlim();
        // One request holds the media lock for longer than the stretch, another waits for it meanwhile.
        var first = new Thread(() =>
        {
            lock (model.MediaPreparationLock)
            {
                holding.Set();
                Thread.Sleep(1000);
            }
        });
        first.Start();
        Assert.True(holding.Wait(TimeSpan.FromSeconds(30)));
        var second = new Thread(() =>
        {
            TensorSharp.Runtime.Scheduling.GpuLockWaiters.EnterBetweenSteps(model.MediaPreparationLock);
            lastRequest = clock.Elapsed;
            Monitor.Exit(model.MediaPreparationLock);
        });
        second.Start();
        while (TensorSharp.Runtime.Scheduling.GpuLockWaiters.Count(model.MediaPreparationLock) == 0) Thread.Sleep(1);

        Assert.Equal(1, service.RunDeferredMediaWarmUps(settle, patience: TimeSpan.FromSeconds(30)));
        first.Join();
        second.Join();
        Assert.Equal(1, model.WarmUps);
        // (It looks every 50 ms: the stretch may count from the look before the lock changed hands.)
        Assert.True(ranAt - lastRequest >= settle - TimeSpan.FromMilliseconds(150), $"began {(ranAt - lastRequest).TotalMilliseconds:F0} ms after the last request");
    }

    /// <summary>Inside a load (the CLI's, a model picked in the Web UI) a warm-up that finds no device memory does not end it, as the
    /// text warm-up does not (DeviceRoomTests): the encoder is there, and the first picture sets it up (MediaRoomTests). Any other
    /// failure ends the load.</summary>
    [Fact]
    public void AWarmUpWithoutDeviceMemoryDoesNotEndTheLoadItRunsIn()
    {
        using var model = new TowerModel(WriteMinimalGguf("m.gguf"));
        model.OnWarmUp = () => throw new InvalidOperationException("the graph run failed: failed to allocate the graph's compute memory");
        model.LoadVisionEncoder("p.gguf");   // threw it
        Assert.True(model.IsVisionEncoderLoaded);
        Assert.Equal(0, model.WarmUps);

        model.OnWarmUp = () => throw new InvalidOperationException("the projector is another model's");
        Assert.Throws<InvalidOperationException>(() => model.LoadVisionEncoder("p.gguf"));
    }

    [Fact]
    public void AWarmUpThatFailsLeavesTheHostServingAndLaterLoadsWarmInside()
    {
        using ModelService service = Service(out Func<TowerModel> loaded);
        service.DeferStartupMediaWarmUps = true;
        service.LoadStartupModel(WriteMinimalGguf("m.gguf"), WriteMinimalGguf("p.gguf"), "cpu");
        TowerModel model = loaded();
        model.OnWarmUp = () => throw new InvalidOperationException("no device memory for the blank frame");

        // Logged, not thrown: the first media request sets the encoder up (and reports a failure) itself.
        Assert.Equal(0, service.RunDeferredMediaWarmUps(settle: TimeSpan.Zero, patience: TimeSpan.FromSeconds(5)));
        Assert.Equal(0, model.PendingMediaWarmUps);
        Assert.False(model.DefersMediaWarmUps);

        // The model was released (an unload does not wait for a use that ended) and the next companion warms in its load.
        model.OnWarmUp = null;
        model.MultimodalInjector.LoadProjectors(WriteMinimalGguf("p2.gguf"));
        Assert.Equal(1, model.WarmUps);
        var unload = System.Diagnostics.Stopwatch.StartNew();
        service.UnloadModel();
        Assert.True(unload.Elapsed < TimeSpan.FromSeconds(1.5), $"the unload took {unload.Elapsed.TotalSeconds:F1} s");
    }
}
