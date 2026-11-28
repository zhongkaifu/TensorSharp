// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.IO;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Models.Backends;

namespace InferenceWeb.Tests;

/// <summary>
/// D05: a model's backend resources (allocator, device group, native context) come from its backend's provider as a
/// reference-counted <see cref="BackendSession"/>; models can share one, and only the last owner retires it.
/// </summary>
public sealed class BackendSessionTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-backend-session-" + Guid.NewGuid().ToString("N"));
    private readonly string _model;

    public BackendSessionTests()
    {
        Directory.CreateDirectory(_dir);
        _model = new DenseDecoderSyntheticModelBuilder { Architecture = "mistral3", LayerCount = 2 }.Write(Path.Combine(_dir, "m.gguf"));
    }

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private static float[] Logits(ModelBase model)
    {
        model.ResetKVCache();
        return (float[])model.Forward(new[] { 1, 2, 3, 4 }).Clone();
    }

    public static TheoryData<BackendType> Backends => new() { BackendType.Cpu, TestGates.PinnedGgmlBackend };

    [Theory]
    [MemberData(nameof(Backends))]
    public void AModelMakesItsOwnSessionAndRetiresIt(BackendType backend)
    {
        ModelBase model = ModelBase.Create(_model, backend, ModelPlacementOptions.Default);
        BackendSession session = model.BackendSession;
        Assert.Equal(backend, session.Backend);
        Assert.Equal(1, session.References);
        Assert.Same(session.Allocator, model.DirectAllocatorForTelemetry);
        model.Dispose();
        Assert.True(session.IsRetired);
    }

    [Theory]
    [MemberData(nameof(Backends))]
    public void ModelsShareASessionAndTheLastOwnerRetiresIt(BackendType backend)
    {
        float[] alone;
        using (ModelBase solo = ModelBase.Create(_model, backend, ModelPlacementOptions.Default))
            alone = Logits(solo);

        BackendSession session = BackendSessions.Create(BackendSessionRequest.Single(backend));
        ModelBase first = ModelBase.Create(_model, session);
        ModelBase second = ModelBase.Create(_model, session);
        Assert.Same(session, first.BackendSession);
        Assert.Same(session, second.BackendSession);
        Assert.Same(first.DirectAllocatorForTelemetry, second.DirectAllocatorForTelemetry);
        Assert.Equal(3, session.References);   // the caller's and the two models'

        Assert.Equal(alone, Logits(first));
        first.Dispose();
        Assert.False(session.IsRetired);   // the second model still runs on it
        Assert.Equal(alone, Logits(second));
        second.Dispose();
        Assert.False(session.IsRetired);   // the caller's reference
        session.Release();
        Assert.True(session.IsRetired);
        Assert.Throws<ObjectDisposedException>(() => ModelBase.Create(_model, session));
    }

    [Fact]
    public void AModelCreatedOnASessionRunsOnTheSessionsBackend()
    {
        BackendSession session = BackendSessions.Create(BackendSessionRequest.Single(BackendType.Cpu));
        try
        {
            ModelBase model = ModelBase.Create(_model, session);
            Assert.Equal(BackendType.Cpu, model.BackendSession.Backend);
            model.Dispose();
        }
        finally { session.Release(); }
        Assert.True(session.IsRetired);
    }

    private sealed class CountingProvider(IBackendSessionProvider inner) : IBackendSessionProvider
    {
        public int Sessions;
        public BackendSession Create(BackendSessionRequest request)
        {
            Sessions++;
            return inner.Create(request);
        }
    }

    [Fact]
    public void TheLoaderAsksTheBackendsProvider()
    {
        IBackendSessionProvider builtIn = BackendSessions.ProviderFor(BackendType.Cpu);
        var counting = new CountingProvider(builtIn);
        Assert.Same(builtIn, BackendSessions.Register(BackendType.Cpu, counting));
        try
        {
            using ModelBase model = ModelBase.Create(_model, BackendType.Cpu, ModelPlacementOptions.Default);
            Assert.Equal(1, counting.Sessions);
        }
        finally
        {
            BackendSessions.Register(BackendType.Cpu, builtIn);
        }
    }
}
